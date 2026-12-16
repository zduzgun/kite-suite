//! Pure-Rust zero-dependency IEEE CRC-32 and hardened ZIP `STORE` reader/writer.

use std::collections::{BTreeMap, HashSet};

use crate::CoreError;

pub const MAX_PROJECT_ARCHIVE_ENTRIES: usize = 4096;
pub const MAX_PROJECT_ARCHIVE_BYTES: usize = 512 * 1024 * 1024;

const CRC32_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = i as u32;
        let mut bit = 0;
        while bit < 8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0xEDB8_8320;
            } else {
                crc >>= 1;
            }
            bit += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
};

/// Computes IEEE 802.3 CRC-32 (`0xEDB88320`) in pure std Rust.
pub fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFF_u32;
    for &b in data {
        let idx = ((crc ^ u32::from(b)) & 0xFF) as usize;
        crc = (crc >> 8) ^ CRC32_TABLE[idx];
    }
    !crc
}

pub(crate) fn validate_zip_entry_name(name: &str) -> Result<(), CoreError> {
    if name.is_empty()
        || name.len() > u16::MAX as usize
        || name.starts_with('/')
        || name.ends_with('/')
        || name.contains('\\')
        || name.contains(':')
        || name.bytes().any(|b| b < 0x20 || b == 0x7F)
    {
        return Err(CoreError::InvalidProjectArchive(format!(
            "unsafe or invalid ZIP entry path {name:?}"
        )));
    }
    for seg in name.split('/') {
        if seg.is_empty() || seg == "." || seg == ".." {
            return Err(CoreError::InvalidProjectArchive(format!(
                "unsafe ZIP path segment in {name:?}"
            )));
        }
    }
    Ok(())
}

fn write_zip_stored_iter<'a, I>(entries: I, hint_cap: usize) -> Result<Vec<u8>, CoreError>
where
    I: IntoIterator<Item = (&'a str, &'a [u8])>,
{
    const DOS_TIME: u16 = 0x0000;
    const DOS_DATE: u16 = 0x5C21; // 2026-01-01
    const VERSION_NEEDED: u16 = 20;
    const VERSION_MADE_BY: u16 = 20;

    let mut out = Vec::with_capacity(hint_cap);
    let mut seen = HashSet::new();

    struct CentralMeta<'a> {
        name: &'a [u8],
        crc: u32,
        size: u32,
        local_offset: u32,
    }

    let mut central = Vec::new();

    for (name, data) in entries {
        validate_zip_entry_name(name)?;
        if !seen.insert(name) {
            return Err(CoreError::InvalidProjectArchive(format!(
                "duplicate ZIP entry {name:?}"
            )));
        }
        let name_bytes = name.as_bytes();
        let name_len = u16::try_from(name_bytes.len()).map_err(|_| {
            CoreError::InvalidProjectArchive(format!("ZIP filename exceeds 64 KiB: {name:?}"))
        })?;
        let size = u32::try_from(data.len()).map_err(|_| {
            CoreError::InvalidProjectArchive(format!("ZIP entry {name:?} exceeds 4 GiB"))
        })?;
        let crc = crc32_ieee(data);
        let local_offset = u32::try_from(out.len()).map_err(|_| {
            CoreError::InvalidProjectArchive("ZIP archive exceeds 4 GiB limit".to_string())
        })?;

        // Local File Header (PK\x03\x04)
        out.extend_from_slice(b"PK\x03\x04");
        out.extend_from_slice(&VERSION_NEEDED.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // general purpose flags
        out.extend_from_slice(&0u16.to_le_bytes()); // compression method 0 (STORED)
        out.extend_from_slice(&DOS_TIME.to_le_bytes());
        out.extend_from_slice(&DOS_DATE.to_le_bytes());
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&size.to_le_bytes());
        out.extend_from_slice(&size.to_le_bytes());
        out.extend_from_slice(&name_len.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // extra field length
        out.extend_from_slice(name_bytes);
        out.extend_from_slice(data);

        central.push(CentralMeta {
            name: name_bytes,
            crc,
            size,
            local_offset,
        });
    }

    let cd_offset = u32::try_from(out.len()).map_err(|_| {
        CoreError::InvalidProjectArchive("ZIP central directory offset exceeds 4 GiB".to_string())
    })?;
    for meta in &central {
        let name_len = meta.name.len() as u16;
        // Central Directory File Header (PK\x01\x02)
        out.extend_from_slice(b"PK\x01\x02");
        out.extend_from_slice(&VERSION_MADE_BY.to_le_bytes());
        out.extend_from_slice(&VERSION_NEEDED.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&DOS_TIME.to_le_bytes());
        out.extend_from_slice(&DOS_DATE.to_le_bytes());
        out.extend_from_slice(&meta.crc.to_le_bytes());
        out.extend_from_slice(&meta.size.to_le_bytes());
        out.extend_from_slice(&meta.size.to_le_bytes());
        out.extend_from_slice(&name_len.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&meta.local_offset.to_le_bytes());
        out.extend_from_slice(meta.name);
    }

    let cd_end = u32::try_from(out.len()).map_err(|_| {
        CoreError::InvalidProjectArchive("ZIP archive exceeds 4 GiB limit".to_string())
    })?;
    let cd_size = cd_end - cd_offset;
    let entry_count = u16::try_from(central.len()).map_err(|_| {
        CoreError::InvalidProjectArchive("ZIP entry count exceeds u16 limit".to_string())
    })?;

    // End of Central Directory Record (PK\x05\x06)
    out.extend_from_slice(b"PK\x05\x06");
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&entry_count.to_le_bytes());
    out.extend_from_slice(&entry_count.to_le_bytes());
    out.extend_from_slice(&cd_size.to_le_bytes());
    out.extend_from_slice(&cd_offset.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());

    Ok(out)
}

/// Writes an uncompressed ZIP (`STORE`, method `0`) archive with IEEE CRC-32 checksums.
pub fn write_zip_stored(entries: &[(&str, &[u8])]) -> Vec<u8> {
    let hint: usize = entries
        .iter()
        .map(|(n, d)| n.len() * 2 + d.len() + 96)
        .sum::<usize>()
        + 64;
    write_zip_stored_iter(entries.iter().copied(), hint)
        .expect("internal ZIP stored export entries must be valid")
}

/// Writes an uncompressed ZIP (`STORE`, method `0`) archive from owned buffers with error checking.
pub fn write_zip_stored_owned(entries: &[(String, Vec<u8>)]) -> Result<Vec<u8>, CoreError> {
    let hint: usize = entries
        .iter()
        .map(|(n, d)| n.len() * 2 + d.len() + 96)
        .sum::<usize>()
        + 64;
    write_zip_stored_iter(
        entries.iter().map(|(n, d)| (n.as_str(), d.as_slice())),
        hint,
    )
}

fn read_u16_le(bytes: &[u8], off: usize) -> Result<u16, CoreError> {
    bytes
        .get(off..off + 2)
        .and_then(|s| s.try_into().ok())
        .map(u16::from_le_bytes)
        .ok_or_else(|| CoreError::InvalidProjectArchive("unexpected EOF reading ZIP u16".to_string()))
}

fn read_u32_le(bytes: &[u8], off: usize) -> Result<u32, CoreError> {
    bytes
        .get(off..off + 4)
        .and_then(|s| s.try_into().ok())
        .map(u32::from_le_bytes)
        .ok_or_else(|| CoreError::InvalidProjectArchive("unexpected EOF reading ZIP u32".to_string()))
}

/// Parses and strictly validates a ZIP (`STORE`) archive against zip-slip, zip-bomb, and CRC corruption.
pub fn read_zip_stored(
    bytes: &[u8],
    max_entries: usize,
    max_total_bytes: usize,
) -> Result<BTreeMap<String, Vec<u8>>, CoreError> {
    if bytes.len() < 22 {
        return Err(CoreError::InvalidProjectArchive(
            "archive is too short to be a valid ZIP container".to_string(),
        ));
    }

    let search_start = bytes.len().saturating_sub(22 + u16::MAX as usize);
    let mut eocd_pos = None;
    let mut pos = bytes.len() - 22;
    loop {
        if &bytes[pos..pos + 4] == b"PK\x05\x06" {
            let comment_len = read_u16_le(bytes, pos + 20)? as usize;
            if pos + 22 + comment_len == bytes.len() {
                eocd_pos = Some(pos);
                break;
            }
        }
        if pos == search_start {
            break;
        }
        pos -= 1;
    }

    let eocd = eocd_pos.ok_or_else(|| {
        CoreError::InvalidProjectArchive("missing ZIP End of Central Directory record".to_string())
    })?;
    let disk_num = read_u16_le(bytes, eocd + 4)?;
    let cd_disk = read_u16_le(bytes, eocd + 6)?;
    let entries_disk = read_u16_le(bytes, eocd + 8)?;
    let total_entries = read_u16_le(bytes, eocd + 10)?;
    let cd_size = read_u32_le(bytes, eocd + 12)?;
    let cd_offset = read_u32_le(bytes, eocd + 16)?;

    if disk_num != 0 || cd_disk != 0 || entries_disk != total_entries {
        return Err(CoreError::InvalidProjectArchive(
            "multi-disk ZIP archives are not supported".to_string(),
        ));
    }
    if total_entries == u16::MAX || cd_size == u32::MAX || cd_offset == u32::MAX {
        return Err(CoreError::InvalidProjectArchive(
            "ZIP64 archives are not supported".to_string(),
        ));
    }
    if usize::from(total_entries) > max_entries {
        return Err(CoreError::InvalidProjectArchive(format!(
            "ZIP archive entry count ({total_entries}) exceeds cap ({max_entries})"
        )));
    }

    let cd_offset_usize = cd_offset as usize;
    let cd_size_usize = cd_size as usize;
    if cd_offset_usize.checked_add(cd_size_usize) != Some(eocd) {
        return Err(CoreError::InvalidProjectArchive(
            "ZIP central directory bounds do not match EOCD offset".to_string(),
        ));
    }

    let mut out = BTreeMap::new();
    let mut cursor = cd_offset_usize;
    let mut cumulative_bytes = 0usize;

    for _ in 0..usize::from(total_entries) {
        if cursor.checked_add(46).is_none_or(|end| end > eocd) {
            return Err(CoreError::InvalidProjectArchive(
                "truncated ZIP central directory header".to_string(),
            ));
        }
        if &bytes[cursor..cursor + 4] != b"PK\x01\x02" {
            return Err(CoreError::InvalidProjectArchive(
                "invalid ZIP central directory signature".to_string(),
            ));
        }
        let flags = read_u16_le(bytes, cursor + 8)?;
        if (flags & 0x0001) != 0 {
            return Err(CoreError::InvalidProjectArchive(
                "encrypted ZIP entries are rejected".to_string(),
            ));
        }
        let method = read_u16_le(bytes, cursor + 10)?;
        if method != 0 {
            return Err(CoreError::InvalidProjectArchive(format!(
                "unsupported ZIP compression method {method} (only STORE method 0 is accepted)"
            )));
        }
        let crc_cd = read_u32_le(bytes, cursor + 16)?;
        let comp_size = read_u32_le(bytes, cursor + 20)? as usize;
        let uncomp_size = read_u32_le(bytes, cursor + 24)? as usize;
        if comp_size != uncomp_size {
            return Err(CoreError::InvalidProjectArchive(
                "STORE entry has mismatched compressed and uncompressed sizes".to_string(),
            ));
        }
        let name_len = read_u16_le(bytes, cursor + 28)? as usize;
        let extra_len = read_u16_le(bytes, cursor + 30)? as usize;
        let comment_len = read_u16_le(bytes, cursor + 32)? as usize;
        let local_offset = read_u32_le(bytes, cursor + 42)? as usize;

        let name_start = cursor + 46;
        let name_end = name_start
            .checked_add(name_len)
            .ok_or_else(|| CoreError::InvalidProjectArchive("ZIP name overflow".to_string()))?;
        let next_cursor = name_end
            .checked_add(extra_len)
            .and_then(|v| v.checked_add(comment_len))
            .ok_or_else(|| CoreError::InvalidProjectArchive("ZIP header overflow".to_string()))?;
        if next_cursor > eocd {
            return Err(CoreError::InvalidProjectArchive(
                "ZIP central directory entry exceeds directory bounds".to_string(),
            ));
        }

        let name = std::str::from_utf8(&bytes[name_start..name_end])
            .map_err(|_| CoreError::InvalidProjectArchive("non-UTF8 ZIP entry name".to_string()))?
            .to_string();
        validate_zip_entry_name(&name)?;
        if out.contains_key(&name) {
            return Err(CoreError::InvalidProjectArchive(format!(
                "duplicate ZIP entry {name:?}"
            )));
        }

        cumulative_bytes = cumulative_bytes.checked_add(uncomp_size).ok_or_else(|| {
            CoreError::InvalidProjectArchive("ZIP uncompressed size overflow".to_string())
        })?;
        if cumulative_bytes > max_total_bytes {
            return Err(CoreError::InvalidProjectArchive(format!(
                "ZIP uncompressed payload ({cumulative_bytes} bytes) exceeds cap ({max_total_bytes} bytes)"
            )));
        }

        // Validate corresponding Local File Header before extracting payload bytes.
        if local_offset.checked_add(30).is_none_or(|end| end > cd_offset_usize) {
            return Err(CoreError::InvalidProjectArchive(format!(
                "ZIP local header out of bounds for {name:?}"
            )));
        }
        if &bytes[local_offset..local_offset + 4] != b"PK\x03\x04" {
            return Err(CoreError::InvalidProjectArchive(format!(
                "invalid ZIP local file header signature for {name:?}"
            )));
        }
        let lf_flags = read_u16_le(bytes, local_offset + 6)?;
        let lf_method = read_u16_le(bytes, local_offset + 8)?;
        if (lf_flags & 0x0001) != 0 || lf_method != 0 {
            return Err(CoreError::InvalidProjectArchive(format!(
                "unsupported local header flags/method for {name:?}"
            )));
        }
        let lf_name_len = read_u16_le(bytes, local_offset + 26)? as usize;
        let lf_extra_len = read_u16_le(bytes, local_offset + 28)? as usize;
        let lf_name_start = local_offset + 30;
        let lf_name_end = lf_name_start + lf_name_len;
        let data_start = lf_name_end
            .checked_add(lf_extra_len)
            .ok_or_else(|| CoreError::InvalidProjectArchive("ZIP data offset overflow".to_string()))?;
        let data_end = data_start
            .checked_add(uncomp_size)
            .ok_or_else(|| CoreError::InvalidProjectArchive("ZIP payload end overflow".to_string()))?;
        if data_end > cd_offset_usize {
            return Err(CoreError::InvalidProjectArchive(format!(
                "ZIP payload exceeds central directory start for {name:?}"
            )));
        }
        if (lf_flags & 0x0008) == 0 {
            let lf_crc = read_u32_le(bytes, local_offset + 14)?;
            let lf_comp = read_u32_le(bytes, local_offset + 18)? as usize;
            let lf_uncomp = read_u32_le(bytes, local_offset + 22)? as usize;
            if lf_crc != crc_cd || lf_comp != comp_size || lf_uncomp != uncomp_size {
                return Err(CoreError::InvalidProjectArchive(format!(
                    "ZIP local/central header metadata mismatch for {name:?}"
                )));
            }
        }
        if bytes.get(lf_name_start..lf_name_end) != Some(name.as_bytes()) {
            return Err(CoreError::InvalidProjectArchive(format!(
                "ZIP local/central header filename mismatch for {name:?}"
            )));
        }

        let payload = &bytes[data_start..data_end];
        let actual_crc = crc32_ieee(payload);
        if actual_crc != crc_cd {
            return Err(CoreError::ProjectIntegrityFailed(format!(
                "CRC-32 mismatch for ZIP entry {name:?}: expected {crc_cd:#010x}, got {actual_crc:#010x}"
            )));
        }

        out.insert(name, payload.to_vec());
        cursor = next_cursor;
    }

    if cursor != eocd {
        return Err(CoreError::InvalidProjectArchive(
            "ZIP central directory trailing garbage detected".to_string(),
        ));
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc32_ieee_matches_standard_check_vector() {
        assert_eq!(crc32_ieee(b"123456789"), 0xCBF4_3926);
        assert_eq!(crc32_ieee(b""), 0x0000_0000);
    }

    #[test]
    fn zip_stored_round_trip_and_security_guards() {
        let entries = vec![
            ("kiteproj.json".to_string(), br#"{"ok":true}"#.to_vec()),
            ("blobs/abc".to_string(), b"hello-world".to_vec()),
        ];
        let archive = write_zip_stored_owned(&entries).expect("write zip");
        let parsed = read_zip_stored(&archive, MAX_PROJECT_ARCHIVE_ENTRIES, MAX_PROJECT_ARCHIVE_BYTES)
            .expect("read zip");
        assert_eq!(parsed.len(), 2);
        assert_eq!(parsed["kiteproj.json"], br#"{"ok":true}"#);
        assert_eq!(parsed["blobs/abc"], b"hello-world");

        // CRC corruption rejected
        let mut corrupted = archive.clone();
        let data_pos = corrupted
            .windows(b"hello-world".len())
            .position(|w| w == b"hello-world")
            .unwrap();
        corrupted[data_pos] ^= 0xFF;
        assert!(matches!(
            read_zip_stored(&corrupted, 16, 1024),
            Err(CoreError::ProjectIntegrityFailed(_))
        ));

        // Zip-slip and drive-letter paths rejected on write
        assert!(matches!(
            write_zip_stored_owned(&[("../escape.txt".to_string(), b"x".to_vec())]),
            Err(CoreError::InvalidProjectArchive(_))
        ));
        assert!(matches!(
            write_zip_stored_owned(&[("C:\\evil.txt".to_string(), b"x".to_vec())]),
            Err(CoreError::InvalidProjectArchive(_))
        ));

        // Zip-slip forged inside raw central directory rejected on read
        let mut forged = write_zip_stored_owned(&[("safe_name.txt".to_string(), b"x".to_vec())]).unwrap();
        let needle = b"safe_name.txt";
        for idx in 0..=forged.len().saturating_sub(needle.len()) {
            if &forged[idx..idx + needle.len()] == needle {
                forged[idx..idx + needle.len()].copy_from_slice(b"../escape.txt");
            }
        }
        assert!(matches!(
            read_zip_stored(&forged, 16, 1024),
            Err(CoreError::InvalidProjectArchive(_))
        ));

        // Caps enforced before allocation
        assert!(matches!(
            read_zip_stored(&archive, 1, 1024),
            Err(CoreError::InvalidProjectArchive(_))
        ));
        assert!(matches!(
            read_zip_stored(&archive, 16, 8),
            Err(CoreError::InvalidProjectArchive(_))
        ));

        // Non-STORE method rejected
        let mut deflated = archive.clone();
        let cd_pos = deflated.windows(4).position(|w| w == b"PK\x01\x02").unwrap();
        deflated[cd_pos + 10] = 8; // Deflate
        assert!(matches!(
            read_zip_stored(&deflated, 16, 1024),
            Err(CoreError::InvalidProjectArchive(_))
        ));
    }
}
