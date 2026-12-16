use std::io::{Read, Seek, SeekFrom, Write};

use crate::error::MdError;

const XTC_MAGIC_1995: i32 = 1995;
const XTC_MAGIC_2023: i32 = 2023;
const FIRST_IDX: usize = 9;

static MAGIC_INTS: [u32; 73] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 8, 10, 12, 16, 20, 25, 32, 40, 50, 64, 80, 101, 128, 161, 203, 256,
    322, 406, 512, 645, 812, 1024, 1290, 1625, 2048, 2580, 3250, 4096, 5060, 6501, 8192, 10321,
    13003, 16384, 20642, 26007, 32768, 41285, 52015, 65536, 82570, 104031, 131072, 165140, 208063,
    262144, 330280, 416127, 524287, 660561, 832255, 1048576, 1321122, 1664510, 2097152, 2642245,
    3329021, 4194304, 5284491, 6658042, 8388607, 10568983, 13316085, 16777216,
];

/// Metadata + byte offset locating a single `.xtc` frame for O(1) random-access seeking.
#[derive(Debug, Clone)]
pub struct XtcFrameIndex {
    pub file_offset: u64,
    pub step: i32,
    pub time_ps: f32,
    pub natoms: usize,
    pub box_angstrom: [f32; 9],
    pub compressed: bool,
    pub magic: i32,
}

#[derive(Debug, Clone)]
pub struct XtcIndex {
    pub natoms: usize,
    pub frames: Vec<XtcFrameIndex>,
}

fn read_be_i32<R: Read>(r: &mut R) -> Result<i32, std::io::Error> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(i32::from_be_bytes(b))
}

fn read_be_u64<R: Read>(r: &mut R) -> Result<u64, std::io::Error> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_be_bytes(b))
}

fn read_be_f32<R: Read>(r: &mut R) -> Result<f32, std::io::Error> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(f32::from_be_bytes(b))
}

/// Scans `.xtc` frame headers in streaming constant memory without decompressing coordinates.
pub fn index_xtc<R: Read + Seek>(reader: &mut R, path_label: &str) -> Result<XtcIndex, MdError> {
    let total_len = reader
        .seek(SeekFrom::End(0))
        .map_err(|source| MdError::Io {
            path: path_label.to_string(),
            source,
        })?;
    reader
        .seek(SeekFrom::Start(0))
        .map_err(|source| MdError::Io {
            path: path_label.to_string(),
            source,
        })?;

    let mut frames = Vec::new();
    let mut expected_natoms: Option<usize> = None;

    loop {
        let frame_offset = reader
            .stream_position()
            .map_err(|source| MdError::Io {
                path: path_label.to_string(),
                source,
            })?;
        if frame_offset >= total_len {
            break;
        }

        let magic = read_be_i32(reader).map_err(|source| MdError::Io {
            path: path_label.to_string(),
            source,
        })?;
        if magic != XTC_MAGIC_1995 && magic != XTC_MAGIC_2023 {
            return Err(MdError::InvalidInput(format!(
                "invalid XTC magic {magic} at offset {frame_offset} in {path_label}"
            )));
        }
        let natoms_i32 = read_be_i32(reader).map_err(|source| MdError::Io {
            path: path_label.to_string(),
            source,
        })?;
        if natoms_i32 <= 0 {
            return Err(MdError::InvalidInput(format!(
                "invalid XTC atom count {natoms_i32} at offset {frame_offset}"
            )));
        }
        let natoms = natoms_i32 as usize;
        if let Some(prev) = expected_natoms {
            if prev != natoms {
                return Err(MdError::InvalidInput(format!(
                    "XTC frame atom count mismatch: expected {prev}, got {natoms}"
                )));
            }
        } else {
            expected_natoms = Some(natoms);
        }

        let step = read_be_i32(reader).map_err(|source| MdError::Io {
            path: path_label.to_string(),
            source,
        })?;
        let time_ps = read_be_f32(reader).map_err(|source| MdError::Io {
            path: path_label.to_string(),
            source,
        })?;
        let mut box_angstrom = [0.0f32; 9];
        for v in &mut box_angstrom {
            *v = read_be_f32(reader).map_err(|source| MdError::Io {
                path: path_label.to_string(),
                source,
            })? * 10.0;
        }

        let compressed = natoms > 9;
        if !compressed {
            let lsize = read_be_i32(reader).map_err(|source| MdError::Io {
                path: path_label.to_string(),
                source,
            })?;
            let skip = (lsize.max(0) as u64).max(natoms as u64 * 3) * 4;
            reader
                .seek(SeekFrom::Current(skip as i64))
                .map_err(|source| MdError::Io {
                    path: path_label.to_string(),
                    source,
                })?;
        } else {
            // Skip lsize (4), precision (4), minMaxInt (24), smallidx (4) = 36 bytes
            reader
                .seek(SeekFrom::Current(36))
                .map_err(|source| MdError::Io {
                    path: path_label.to_string(),
                    source,
                })?;
            let nbytes = if magic == XTC_MAGIC_2023 {
                read_be_u64(reader).map_err(|source| MdError::Io {
                    path: path_label.to_string(),
                    source,
                })?
            } else {
                u64::from(
                    read_be_i32(reader)
                        .map_err(|source| MdError::Io {
                            path: path_label.to_string(),
                            source,
                        })?
                        .max(0) as u32,
                )
            };
            let padded = nbytes.div_ceil(4) * 4;
            reader
                .seek(SeekFrom::Current(padded as i64))
                .map_err(|source| MdError::Io {
                    path: path_label.to_string(),
                    source,
                })?;
        }

        frames.push(XtcFrameIndex {
            file_offset: frame_offset,
            step,
            time_ps,
            natoms,
            box_angstrom,
            compressed,
            magic,
        });
    }

    if frames.is_empty() {
        return Err(MdError::InvalidInput(format!(
            "XTC file {path_label} contains zero frames"
        )));
    }

    Ok(XtcIndex {
        natoms: expected_natoms.unwrap_or(0),
        frames,
    })
}

/// Decodes a single XTC frame (in Ångströms) from an arbitrary file offset.
pub fn read_xtc_frame<R: Read + Seek>(
    reader: &mut R,
    meta: &XtcFrameIndex,
    path_label: &str,
) -> Result<Vec<f32>, MdError> {
    reader
        .seek(SeekFrom::Start(meta.file_offset + 52))
        .map_err(|source| MdError::Io {
            path: path_label.to_string(),
            source,
        })?;

    if !meta.compressed {
        let _lsize = read_be_i32(reader).map_err(|source| MdError::Io {
            path: path_label.to_string(),
            source,
        })?;
        let mut out = vec![0.0f32; meta.natoms * 3];
        for v in &mut out {
            *v = read_be_f32(reader).map_err(|source| MdError::Io {
                path: path_label.to_string(),
                source,
            })? * 10.0;
        }
        return Ok(out);
    }

    let lsize = read_be_i32(reader).map_err(|source| MdError::Io {
        path: path_label.to_string(),
        source,
    })? as usize;
    let precision = read_be_f32(reader).map_err(|source| MdError::Io {
        path: path_label.to_string(),
        source,
    })?;
    if !precision.is_finite() || precision <= 0.0 {
        return Err(MdError::InvalidInput(format!(
            "invalid XTC precision {precision} at offset {}",
            meta.file_offset
        )));
    }

    let mut min_max = [0i32; 6];
    for v in &mut min_max {
        *v = read_be_i32(reader).map_err(|source| MdError::Io {
            path: path_label.to_string(),
            source,
        })?;
    }
    let smallidx_init = read_be_i32(reader).map_err(|source| MdError::Io {
        path: path_label.to_string(),
        source,
    })?;
    let nbytes = if meta.magic == XTC_MAGIC_2023 {
        read_be_u64(reader).map_err(|source| MdError::Io {
            path: path_label.to_string(),
            source,
        })? as usize
    } else {
        read_be_i32(reader)
            .map_err(|source| MdError::Io {
                path: path_label.to_string(),
                source,
            })?
            .max(0) as usize
    };
    let padded = nbytes.div_ceil(4) * 4;
    let mut cbuf = vec![0u8; padded];
    reader
        .read_exact(&mut cbuf)
        .map_err(|source| MdError::Io {
            path: path_label.to_string(),
            source,
        })?;

    decode_compressed_coords(&cbuf, lsize, precision, min_max, smallidx_init)
}

fn size_of_int(size: u32) -> usize {
    let mut num = 1u64;
    let mut nbits = 0usize;
    let target = u64::from(size);
    while target >= num && nbits < 32 {
        nbits += 1;
        num <<= 1;
    }
    nbits
}

fn size_of_ints(sizes: [u32; 3]) -> usize {
    let mut bytes = [0u32; 32];
    let mut num_of_bytes = 1usize;
    bytes[0] = 1;
    for &s in &sizes {
        let mut tmp = 0u64;
        for byte in bytes.iter_mut().take(num_of_bytes) {
            tmp += u64::from(*byte) * u64::from(s);
            *byte = (tmp & 0xff) as u32;
            tmp >>= 8;
        }
        while tmp != 0 {
            bytes[num_of_bytes] = (tmp & 0xff) as u32;
            num_of_bytes += 1;
            tmp >>= 8;
        }
    }
    let mut num = 1u32;
    num_of_bytes -= 1;
    let mut num_of_bits = 0usize;
    while bytes[num_of_bytes] >= num {
        num_of_bits += 1;
        num <<= 1;
    }
    num_of_bits + num_of_bytes * 8
}

struct XdrBitReader<'a> {
    buf: &'a [u8],
    cnt: usize,
    last_bb0: usize,
    last_bb1: u64,
}

impl<'a> XdrBitReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self {
            buf,
            cnt: 0,
            last_bb0: 0,
            last_bb1: 0,
        }
    }

    fn read_byte(&mut self) -> Result<u8, MdError> {
        let b = *self
            .buf
            .get(self.cnt)
            .ok_or_else(|| MdError::InvalidInput("XTC bitstream overrun".to_string()))?;
        self.cnt += 1;
        self.last_bb1 = (self.last_bb1 << 8) | u64::from(b);
        Ok(((self.last_bb1 >> self.last_bb0) & 0xff) as u8)
    }

    fn read_bits(&mut self, mut nbits: usize) -> Result<u32, MdError> {
        if nbits == 0 {
            return Ok(0);
        }
        let mask = if nbits >= 32 {
            u64::from(u32::MAX)
        } else {
            (1u64 << nbits) - 1
        };
        let mut num = 0u64;
        while nbits >= 8 {
            let b = *self
                .buf
                .get(self.cnt)
                .ok_or_else(|| MdError::InvalidInput("XTC bitstream overrun".to_string()))?;
            self.cnt += 1;
            self.last_bb1 = (self.last_bb1 << 8) | u64::from(b);
            num |= ((self.last_bb1 >> self.last_bb0) & 0xff) << (nbits - 8);
            nbits -= 8;
        }
        if nbits > 0 {
            if self.last_bb0 < nbits {
                let b = *self
                    .buf
                    .get(self.cnt)
                    .ok_or_else(|| MdError::InvalidInput("XTC bitstream overrun".to_string()))?;
                self.cnt += 1;
                self.last_bb0 += 8;
                self.last_bb1 = (self.last_bb1 << 8) | u64::from(b);
            }
            self.last_bb0 -= nbits;
            num |= (self.last_bb1 >> self.last_bb0) & ((1u64 << nbits) - 1);
        }
        Ok((num & mask) as u32)
    }

    fn read_ints(&mut self, mut nbits: usize, sizes: [u32; 3]) -> Result<[i32; 3], MdError> {
        let mut int_bytes = [0u32; 32];
        let mut nbytes = 0usize;
        while nbits > 8 {
            int_bytes[nbytes] = u32::from(self.read_byte()?);
            nbytes += 1;
            nbits -= 8;
        }
        if nbits > 0 {
            int_bytes[nbytes] = self.read_bits(nbits)?;
            nbytes += 1;
        }
        let mut nums = [0i32; 3];
        for i in (1..=2).rev() {
            let s = u64::from(sizes[i]);
            let mut rem = 0u64;
            for j in (0..nbytes).rev() {
                let num = (rem << 8) | u64::from(int_bytes[j]);
                let q = num / s;
                int_bytes[j] = q as u32;
                rem = num - q * s;
            }
            nums[i] = rem as i32;
        }
        nums[0] = (int_bytes[0]
            | (int_bytes[1] << 8)
            | (int_bytes[2] << 16)
            | (int_bytes[3] << 24)) as i32;
        Ok(nums)
    }
}

fn decode_compressed_coords(
    cbuf: &[u8],
    lsize: usize,
    precision: f32,
    min_max: [i32; 6],
    mut smallidx: i32,
) -> Result<Vec<f32>, MdError> {
    let sizeint = [
        (min_max[3] - min_max[0] + 1) as u32,
        (min_max[4] - min_max[1] + 1) as u32,
        (min_max[5] - min_max[2] + 1) as u32,
    ];
    let mut bitsizeint = [0usize; 3];
    let bitsize = if (sizeint[0] | sizeint[1] | sizeint[2]) > 0x00ff_ffff {
        bitsizeint[0] = size_of_int(sizeint[0]);
        bitsizeint[1] = size_of_int(sizeint[1]);
        bitsizeint[2] = size_of_int(sizeint[2]);
        0usize
    } else {
        size_of_ints(sizeint)
    };

    if smallidx < 0 || (smallidx as usize) >= MAGIC_INTS.len() {
        return Err(MdError::InvalidInput(format!(
            "invalid XTC smallidx {smallidx}"
        )));
    }
    let tmp_idx = (smallidx as usize).saturating_sub(1).max(FIRST_IDX);
    let mut smaller = (MAGIC_INTS[tmp_idx] / 2) as i32;
    let mut smallnum = (MAGIC_INTS[smallidx as usize] / 2) as i32;
    let mut sizesmall = [MAGIC_INTS[smallidx as usize]; 3];

    let scale = 10.0 / precision; // nm / precision -> A
    let mut reader = XdrBitReader::new(cbuf);
    let mut out = vec![0.0f32; lsize * 3];
    let mut lfp = 0usize;
    // Per GROMACS xdr3dfcoord spec, `run` persists across atoms whenever `flag == 0`.
    let mut run = 0usize;
    let mut i = 0usize;

    while i < lsize {
        let mut thiscoord = if bitsize == 0 {
            [
                reader.read_bits(bitsizeint[0])? as i32,
                reader.read_bits(bitsizeint[1])? as i32,
                reader.read_bits(bitsizeint[2])? as i32,
            ]
        } else {
            reader.read_ints(bitsize, sizeint)?
        };
        i += 1;
        thiscoord[0] += min_max[0];
        thiscoord[1] += min_max[1];
        thiscoord[2] += min_max[2];

        let mut prevcoord = thiscoord;
        let flag = reader.read_bits(1)?;
        let mut is_smaller: i32 = 0;
        if flag == 1 {
            let r = reader.read_bits(5)? as usize;
            let rem = r % 3;
            run = r - rem;
            is_smaller = (rem as i32) - 1;
        }

        if run > 0 {
            for k in (0..run).step_by(3) {
                let mut cur = reader.read_ints(smallidx as usize, sizesmall)?;
                i += 1;
                cur[0] += prevcoord[0] - smallnum;
                cur[1] += prevcoord[1] - smallnum;
                cur[2] += prevcoord[2] - smallnum;
                thiscoord = cur;
                if k == 0 {
                    std::mem::swap(&mut thiscoord, &mut prevcoord);
                    if lfp + 3 <= out.len() {
                        out[lfp] = prevcoord[0] as f32 * scale;
                        out[lfp + 1] = prevcoord[1] as f32 * scale;
                        out[lfp + 2] = prevcoord[2] as f32 * scale;
                        lfp += 3;
                    }
                } else {
                    prevcoord = thiscoord;
                }
                if lfp + 3 <= out.len() {
                    out[lfp] = thiscoord[0] as f32 * scale;
                    out[lfp + 1] = thiscoord[1] as f32 * scale;
                    out[lfp + 2] = thiscoord[2] as f32 * scale;
                    lfp += 3;
                }
            }
        } else if lfp + 3 <= out.len() {
            out[lfp] = thiscoord[0] as f32 * scale;
            out[lfp + 1] = thiscoord[1] as f32 * scale;
            out[lfp + 2] = thiscoord[2] as f32 * scale;
            lfp += 3;
        }

        smallidx += is_smaller;
        if smallidx < 0 || (smallidx as usize) >= MAGIC_INTS.len() {
            return Err(MdError::InvalidInput(format!(
                "XTC smallidx out of range during decode: {smallidx}"
            )));
        }
        if is_smaller < 0 {
            smallnum = smaller;
            smaller = if smallidx as usize > FIRST_IDX {
                (MAGIC_INTS[smallidx as usize - 1] / 2) as i32
            } else {
                0
            };
        } else if is_smaller > 0 {
            smaller = smallnum;
            smallnum = (MAGIC_INTS[smallidx as usize] / 2) as i32;
        }
        sizesmall = [MAGIC_INTS[smallidx as usize]; 3];
        if sizesmall[0] == 0 {
            return Err(MdError::InvalidInput("XTC sizesmall became 0".to_string()));
        }
    }

    Ok(out)
}

struct XdrBitWriter {
    bytes: Vec<u8>,
    bit_pos_in_byte: u8,
    current_byte: u8,
}

impl XdrBitWriter {
    fn new() -> Self {
        Self {
            bytes: Vec::with_capacity(4096),
            bit_pos_in_byte: 0,
            current_byte: 0,
        }
    }

    fn write_bits(&mut self, val: u32, mut nbits: usize) {
        while nbits > 0 {
            let avail = (8 - self.bit_pos_in_byte) as usize;
            let take = nbits.min(avail);
            let shift_src = nbits - take;
            let bits = ((val >> shift_src) & ((1u32 << take) - 1)) as u8;
            let shift_dst = avail - take;
            self.current_byte |= bits << shift_dst;
            self.bit_pos_in_byte += take as u8;
            nbits -= take;
            if self.bit_pos_in_byte == 8 {
                self.bytes.push(self.current_byte);
                self.current_byte = 0;
                self.bit_pos_in_byte = 0;
            }
        }
    }

    fn write_ints(&mut self, mut nbits: usize, sizes: [u32; 3], nums: [u32; 3]) {
        // Pack mixed-radix integer: P = ((nums[0] * sizes[1] + nums[1]) * sizes[2] + nums[2])
        let mut int_bytes = [0u32; 32];
        let mut nbytes = 4usize;
        int_bytes[0] = nums[0] & 0xff;
        int_bytes[1] = (nums[0] >> 8) & 0xff;
        int_bytes[2] = (nums[0] >> 16) & 0xff;
        int_bytes[3] = (nums[0] >> 24) & 0xff;

        for (&s, &rem) in [sizes[1], sizes[2]].iter().zip([nums[1], nums[2]].iter()) {
            let mut carry = u64::from(rem);
            for b in int_bytes.iter_mut().take(nbytes) {
                let prod = u64::from(*b) * u64::from(s) + carry;
                *b = (prod & 0xff) as u32;
                carry = prod >> 8;
            }
            while carry != 0 {
                int_bytes[nbytes] = (carry & 0xff) as u32;
                nbytes += 1;
                carry >>= 8;
            }
        }

        let mut idx = 0usize;
        while nbits > 8 {
            self.write_bits(int_bytes[idx], 8);
            idx += 1;
            nbits -= 8;
        }
        if nbits > 0 {
            self.write_bits(int_bytes[idx], nbits);
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.bit_pos_in_byte > 0 {
            self.bytes.push(self.current_byte);
        }
        self.bytes
    }
}

/// Encodes one frame into valid GROMACS `.xtc` (magic 1995) format, converting Å -> nm.
/// Compatible with GROMACS, VMD, and Mol*'s `parseXtc`.
pub fn write_xtc_frame<W: Write>(
    writer: &mut W,
    step: i32,
    time_ps: f32,
    box_angstrom: [f32; 9],
    coords_angstrom: &[f32],
    precision: f32,
) -> Result<(), MdError> {
    if !coords_angstrom.len().is_multiple_of(3) {
        return Err(MdError::InvalidInput(
            "XTC frame coords must have length divisible by 3".to_string(),
        ));
    }
    let natoms = coords_angstrom.len() / 3;
    writer
        .write_all(&XTC_MAGIC_1995.to_be_bytes())
        .map_err(|source| MdError::Io {
            path: "xtc-write".into(),
            source,
        })?;
    writer
        .write_all(&(natoms as i32).to_be_bytes())
        .map_err(|source| MdError::Io {
            path: "xtc-write".into(),
            source,
        })?;
    writer
        .write_all(&step.to_be_bytes())
        .map_err(|source| MdError::Io {
            path: "xtc-write".into(),
            source,
        })?;
    writer
        .write_all(&time_ps.to_be_bytes())
        .map_err(|source| MdError::Io {
            path: "xtc-write".into(),
            source,
        })?;
    for v in box_angstrom {
        writer
            .write_all(&(v * 0.1).to_be_bytes())
            .map_err(|source| MdError::Io {
                path: "xtc-write".into(),
                source,
            })?;
    }

    if natoms <= 9 {
        writer
            .write_all(&((natoms * 3) as i32).to_be_bytes())
            .map_err(|source| MdError::Io {
                path: "xtc-write".into(),
                source,
            })?;
        for &c in coords_angstrom {
            writer
                .write_all(&(c * 0.1).to_be_bytes())
                .map_err(|source| MdError::Io {
                    path: "xtc-write".into(),
                    source,
                })?;
        }
        return Ok(());
    }

    let scale = f64::from(precision) * 0.1; // A -> quantized int
    let mut qcoords = Vec::with_capacity(coords_angstrom.len());
    let mut min_int = [i32::MAX; 3];
    let mut max_int = [i32::MIN; 3];
    for c in coords_angstrom.as_chunks::<3>().0 {
        let qx = (f64::from(c[0]) * scale).round() as i32;
        let qy = (f64::from(c[1]) * scale).round() as i32;
        let qz = (f64::from(c[2]) * scale).round() as i32;
        min_int[0] = min_int[0].min(qx);
        min_int[1] = min_int[1].min(qy);
        min_int[2] = min_int[2].min(qz);
        max_int[0] = max_int[0].max(qx);
        max_int[1] = max_int[1].max(qy);
        max_int[2] = max_int[2].max(qz);
        qcoords.push([qx, qy, qz]);
    }
    let sizeint = [
        (max_int[0] - min_int[0] + 1).max(1) as u32,
        (max_int[1] - min_int[1] + 1).max(1) as u32,
        (max_int[2] - min_int[2] + 1).max(1) as u32,
    ];
    let bitsize = if (sizeint[0] | sizeint[1] | sizeint[2]) > 0x00ff_ffff {
        0usize
    } else {
        size_of_ints(sizeint)
    };
    let bitsizeint = [
        size_of_int(sizeint[0]),
        size_of_int(sizeint[1]),
        size_of_int(sizeint[2]),
    ];

    // Use a generous initial smallidx (without multi-step run encoding -> flag = 0 per atom, exact & Mol*-verified)
    let smallidx = FIRST_IDX as i32 + 12;
    let mut bw = XdrBitWriter::new();
    for q in qcoords {
        let u = [
            (q[0] - min_int[0]) as u32,
            (q[1] - min_int[1]) as u32,
            (q[2] - min_int[2]) as u32,
        ];
        if bitsize == 0 {
            bw.write_bits(u[0], bitsizeint[0]);
            bw.write_bits(u[1], bitsizeint[1]);
            bw.write_bits(u[2], bitsizeint[2]);
        } else {
            bw.write_ints(bitsize, sizeint, u);
        }
        bw.write_bits(0, 1); // flag = 0 (no run)
    }

    let cbuf = bw.finish();
    let nbytes = cbuf.len();
    let padded = nbytes.div_ceil(4) * 4;

    let mut header_tail = Vec::with_capacity(40);
    header_tail.extend_from_slice(&(natoms as i32).to_be_bytes());
    header_tail.extend_from_slice(&precision.to_be_bytes());
    for v in min_int {
        header_tail.extend_from_slice(&v.to_be_bytes());
    }
    for v in max_int {
        header_tail.extend_from_slice(&v.to_be_bytes());
    }
    header_tail.extend_from_slice(&smallidx.to_be_bytes());
    header_tail.extend_from_slice(&(nbytes as i32).to_be_bytes());

    writer
        .write_all(&header_tail)
        .map_err(|source| MdError::Io {
            path: "xtc-write".into(),
            source,
        })?;
    writer.write_all(&cbuf).map_err(|source| MdError::Io {
        path: "xtc-write".into(),
        source,
    })?;
    if padded > nbytes {
        writer
            .write_all(&vec![0u8; padded - nbytes])
            .map_err(|source| MdError::Io {
                path: "xtc-write".into(),
                source,
            })?;
    }
    Ok(())
}
