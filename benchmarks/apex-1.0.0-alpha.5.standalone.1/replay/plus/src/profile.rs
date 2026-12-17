use std::ffi::OsStr;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Profile {
    Hop,
    #[default]
    Cruise,
    Soar,
    Apex,
    ApexPlus,
}

impl Profile {
    pub(crate) const ALL: [Self; 5] = [Self::Hop, Self::Cruise, Self::Soar, Self::Apex, Self::ApexPlus];

    pub(crate) fn parse(name: &OsStr) -> Result<Self, String> {
        if name == "apex-plus" { return Ok(Self::ApexPlus); }
        Self::ALL
            .into_iter()
            .find(|profile| name == OsStr::new(profile.name()))
            .ok_or_else(|| format!("unknown mode {:?}; use hop, cruise, soar, apex, or apex+", name))
    }

    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Hop => "hop",
            Self::Cruise => "cruise",
            Self::Soar => "soar",
            Self::Apex => "apex",
            Self::ApexPlus => "apex+",
        }
    }

    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Hop => "Hop (fast)",
            Self::Cruise => "Cruise (balanced, default)",
            Self::Soar => "Soar (deep)",
            Self::Apex => "Apex (max)",
            Self::ApexPlus => "Apex+ (with KITE2)",
        }
    }

    pub(crate) const ENGINES: [&'static str; 4] = ["kite3", "qvina2", "gnina", "kite_ga"];

    pub(crate) fn engines(self) -> &'static [&'static str] {
        match self {
            Self::Hop => &["kite_ga"],
            Self::Cruise => &["qvina2", "kite_ga"],
            Self::Soar => &["qvina2", "gnina", "kite_ga"],
            Self::Apex => &Self::ENGINES,
            Self::ApexPlus => &["kite3", "qvina2", "gnina", "kite_ga", "kite2"],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn release_profiles_preserve_engine_order_and_default() {
        assert_eq!(Profile::default(), Profile::Cruise);
        for (name, expected) in [
            ("hop", &["kite_ga"][..]),
            ("cruise", &["qvina2", "kite_ga"]),
            ("soar", &["qvina2", "gnina", "kite_ga"]),
            ("apex", &Profile::ENGINES),
        ] {
            let profile = Profile::parse(OsStr::new(name)).unwrap();
            assert_eq!(profile.name(), name);
            assert_eq!(profile.engines(), expected);
        }
        assert!(Profile::parse(OsStr::new("turbo")).is_err());
        assert!(Profile::parse(OsStr::new("")).is_err());
    }
}

#[cfg(any(feature = "embedded-cnn", test))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum OutputPoses {
    Top(usize),
    All,
}

#[cfg(any(feature = "embedded-cnn", test))]
impl Default for OutputPoses {
    fn default() -> Self {
        Self::Top(10)
    }
}

#[cfg(any(feature = "embedded-cnn", test))]
impl OutputPoses {
    pub(crate) fn parse(value: &OsStr) -> Result<Self, String> {
        if value == "all" {
            return Ok(Self::All);
        }
        value
            .to_str()
            .filter(|text| text.bytes().all(|byte| byte.is_ascii_digit()))
            .and_then(|text| text.parse::<usize>().ok())
            .filter(|&count| count > 0)
            .map(Self::Top)
            .ok_or_else(|| format!("invalid --output-poses value {:?}; use a positive integer or all", value))
    }

    pub(crate) fn count(self, scored: usize) -> usize {
        match self {
            Self::Top(count) => count.min(scored),
            Self::All => scored,
        }
    }
}
