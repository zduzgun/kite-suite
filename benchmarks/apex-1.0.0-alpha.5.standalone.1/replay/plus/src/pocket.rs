use std::{env, fs, io::{self, Write}, path::{Path, PathBuf}, time::{SystemTime, UNIX_EPOCH}};

const FIELDS: [&str; 6] = ["center_x", "center_y", "center_z", "size_x", "size_y", "size_z"];

pub(crate) struct TextBox {
    pub path: PathBuf,
    json: String,
    pub original_text: String,
}

impl TextBox {
    pub(crate) fn open(source: &Path) -> Result<Self, String> {
        let text = fs::read_to_string(source)
            .map_err(|err| format!("{}: {err}", source.display()))?;
        let json = parse_text_box(&text)
            .map_err(|err| format!("{}: {err}", source.display()))?;

        // The engine readers take paths. Keep the translated input private and
        // keep the normal result directory uncreated until all searches finish.
        let temp = env::temp_dir();
        let pid = std::process::id();
        let stamp = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_nanos();
        for attempt in 0..16 {
            let path = temp.join(format!("kite-apex-pocket-{pid}-{stamp}-{attempt}.json"));
            let mut options = fs::OpenOptions::new();
            options.write(true).create_new(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                options.mode(0o600);
            }
            match options.open(&path) {
                Ok(mut file) => {
                    let pocket = Self { path, json, original_text: text };
                    let written = file.write_all(pocket.json.as_bytes());
                    drop(file);
                    written.map_err(|err| format!("{}: {err}", pocket.path.display()))?;
                    return Ok(pocket);
                }
                Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(err) => return Err(format!("{}: {err}", path.display())),
            }
        }
        Err(format!("could not create a temporary pocket file in {}", temp.display()))
    }

    pub(crate) fn save(&self, output: &Path) -> Result<(), String> {
        let path = output.join("pocket.json");
        fs::write(&path, &self.json).map_err(|err| format!("{}: {err}", path.display()))
    }
}

impl Drop for TextBox {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

fn parse_text_box(text: &str) -> Result<String, String> {
    let mut values: [Option<String>; 6] = Default::default();
    for (index, raw) in text.trim_start_matches('\u{feff}').lines().enumerate() {
        let line = raw.split('#').next().unwrap_or_default().trim();
        if line.is_empty() {
            continue;
        }
        let number = index + 1;
        let (key, token) = line
            .split_once('=')
            .ok_or_else(|| format!("line {number}: expected field = value"))?;
        let key = key.trim();
        let position = FIELDS
            .iter()
            .position(|name| name.eq_ignore_ascii_case(key))
            .ok_or_else(|| format!("line {number}: unknown pocket field {key:?}"))?;
        if values[position].is_some() {
            return Err(format!("line {number}: duplicate pocket field {key:?}"));
        }
        let token = token.trim().replace(',', ".");
        let value = token
            .parse::<f64>()
            .map_err(|_| format!("line {number}: invalid number for {key}"))?;
        if !value.is_finite() || (position >= 3 && value <= 0.0) {
            return Err(format!(
                "line {number}: {key} must be finite and pocket sizes must be positive"
            ));
        }
        // Keep the exact decimal spelling when it is already a JSON number.
        // Engine readers then receive the same token as in an equivalent JSON input.
        let token = if serde_json::from_str::<serde_json::Number>(&token).is_ok() {
            token
        } else {
            value.to_string()
        };
        values[position] = Some(token);
    }

    let values = values
        .into_iter()
        .zip(FIELDS)
        .map(|(value, name)| value.ok_or_else(|| format!("missing pocket field {name}")))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(format!(
        "{{\"center_A\":[{}],\"size_A\":[{}]}}\n",
        values[..3].join(","),
        values[3..].join(","),
    ))
}
