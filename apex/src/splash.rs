use std::io::{self, IsTerminal, Write};
use std::time::{Duration, Instant};

const QUERY: &[u8] = b"\x1b[c";
const GRAPHIC_MARGIN_ROWS: u32 = 4;
const TIMEOUT: Duration = Duration::from_millis(160);
const LOGO: &str = r#"##  ##  ######  ########  #######
## ##     ##       ##     ##
####      ##       ##     ######
## ##     ##       ##     ##
##  ##  ######     ##     #######"#;

#[cfg(feature = "embedded-cnn")]
pub(crate) fn progress_columns() -> Option<usize> {
    #[cfg(any(target_os = "linux", windows))]
    return platform::progress_columns();
    #[cfg(not(any(target_os = "linux", windows)))]
    None
}

pub fn print() -> io::Result<bool> {
    let mut out = io::stdout().lock();
    if io::stdin().is_terminal() && platform::show(&mut out)? {
        return Ok(true);
    }
    writeln!(out, "{LOGO}")?;
    Ok(false)
}

// DA1's first number is the terminal class. Only feature number 4
// in the remaining fields advertises SIXEL.
fn da_features(reply: &[u8]) -> Option<bool> {
    let fields = reply.strip_prefix(b"\x1b[?")?.strip_suffix(b"c")?;
    let mut numbers = fields.split(|&b| b == b';');
    let valid = |field: &[u8]| !field.is_empty() && field.iter().all(u8::is_ascii_digit);
    if !valid(numbers.next()?) {
        return None;
    }
    let mut sixel = false;
    for feature in numbers {
        if !valid(feature) {
            return None;
        }
        sixel |= feature == b"4";
    }
    Some(sixel)
}

fn cell_dimensions(reply: &[u8]) -> Option<(u32, u32)> {
    let fields = reply.strip_prefix(b"\x1b[6;")?.strip_suffix(b"t")?;
    let (height, width) = std::str::from_utf8(fields).ok()?.split_once(';')?;
    let height = height.parse::<u32>().ok()?;
    let width = width.parse::<u32>().ok()?;
    ((1..=128).contains(&width) && (1..=128).contains(&height)).then_some((width, height))
}

const FRAMES: &[(u32, u32, &[u8])] = &[
    (
        1920,
        1080,
        include_bytes!("../assets/splash/kite-1920.sixel"),
    ),
    (
        1600,
        900,
        include_bytes!("../assets/splash/kite-1600.sixel"),
    ),
    (
        1280,
        720,
        include_bytes!("../assets/splash/kite-1280.sixel"),
    ),
    (
        1152,
        648,
        include_bytes!("../assets/splash/kite-1152.sixel"),
    ),
    (960, 540, include_bytes!("../assets/splash/kite-960.sixel")),
    (864, 486, include_bytes!("../assets/splash/kite-864.sixel")),
    (720, 405, include_bytes!("../assets/splash/kite-720.sixel")),
    (512, 288, include_bytes!("../assets/splash/kite-512.sixel")),
    (320, 180, include_bytes!("../assets/splash/kite-320.sixel")),
];

fn image(width: u32, height: u32) -> Option<&'static [u8]> {
    FRAMES
        .iter()
        .find_map(|&(w, h, pixels)| (w <= width && h <= height).then_some(pixels))
}

fn draw(out: &mut impl Write, frame: &[u8]) -> io::Result<bool> {
    out.write_all(frame)?;
    out.write_all(b"\r\n")?;
    out.flush()?;
    Ok(true)
}

#[cfg(target_os = "linux")]
mod platform {
    use super::*;
    use std::{mem::MaybeUninit, os::fd::AsRawFd};

    #[cfg(feature = "embedded-cnn")]
    pub(super) fn progress_columns() -> Option<usize> {
        let mut size = MaybeUninit::<libc::winsize>::uninit();
        let result = unsafe { libc::ioctl(io::stderr().as_raw_fd(), libc::TIOCGWINSZ, size.as_mut_ptr()) };
        (result == 0).then(|| unsafe { size.assume_init().ws_col as usize }).filter(|&width| width > 0)
    }

    struct SignalMask(libc::sigset_t);

    impl SignalMask {
        fn during_probe() -> Option<Self> {
            unsafe {
                let mut set = MaybeUninit::uninit();
                libc::sigemptyset(set.as_mut_ptr());
                for signal in [libc::SIGINT, libc::SIGQUIT, libc::SIGTSTP, libc::SIGTERM] {
                    libc::sigaddset(set.as_mut_ptr(), signal);
                }
                let mut original = MaybeUninit::uninit();
                if libc::pthread_sigmask(libc::SIG_BLOCK, set.as_ptr(), original.as_mut_ptr()) != 0
                {
                    return None;
                }
                Some(Self(original.assume_init()))
            }
        }
    }

    impl Drop for SignalMask {
        fn drop(&mut self) {
            unsafe { libc::pthread_sigmask(libc::SIG_SETMASK, &self.0, std::ptr::null_mut()) };
        }
    }

    struct InputMode(libc::c_int, libc::termios);

    impl Drop for InputMode {
        fn drop(&mut self) {
            unsafe { libc::tcsetattr(self.0, libc::TCSANOW, &self.1) };
        }
    }

    fn ready(fd: libc::c_int, wait_ms: libc::c_int) -> bool {
        let mut event = libc::pollfd {
            fd,
            events: libc::POLLIN,
            revents: 0,
        };
        (unsafe { libc::poll(&mut event, 1, wait_ms) }) == 1 && event.revents & libc::POLLIN != 0
    }

    pub fn show(out: &mut impl Write) -> io::Result<bool> {
        let input = io::stdin().as_raw_fd();
        let output = io::stdout().as_raw_fd();
        // Use the same foreground TTY for requests and replies.
        let mut info = MaybeUninit::<libc::stat>::uninit();
        let mut output_info = MaybeUninit::<libc::stat>::uninit();
        if !unsafe {
            libc::tcgetpgrp(input) == libc::getpgrp()
                && libc::fstat(input, info.as_mut_ptr()) == 0
                && libc::fstat(output, output_info.as_mut_ptr()) == 0
                && info.assume_init().st_rdev == output_info.assume_init().st_rdev
        } {
            return Ok(false);
        }

        let mut size = MaybeUninit::<libc::winsize>::uninit();
        if unsafe { libc::ioctl(output, libc::TIOCGWINSZ, size.as_mut_ptr()) } != 0 {
            return Ok(false);
        }
        let size = unsafe { size.assume_init() };
        let columns = u32::from(size.ws_col);
        let rows = u32::from(size.ws_row);
        if columns < 32 || rows <= GRAPHIC_MARGIN_ROWS {
            return Ok(false);
        }
        let query_pixels = size.ws_xpixel == 0 || size.ws_ypixel == 0;
        let Some((cell_width, cell_height)) = probe(input, out, query_pixels)? else {
            return Ok(false);
        };
        let width = if size.ws_xpixel == 0 {
            columns * cell_width
        } else {
            u32::from(size.ws_xpixel)
        };
        let height = if size.ws_ypixel == 0 {
            rows.saturating_sub(GRAPHIC_MARGIN_ROWS) * cell_height
        } else {
            u32::from(size.ws_ypixel) * rows.saturating_sub(GRAPHIC_MARGIN_ROWS) / rows
        };
        if width >= 2560 && height >= 1440 {
            return draw(out, include_bytes!("../assets/splash/kite-2560.sixel"));
        }
        if width >= 2304 && height >= 1296 {
            return draw(out, include_bytes!("../assets/splash/kite-2304.sixel"));
        }
        match image(width, height) {
            Some(frame) => draw(out, frame),
            None => Ok(false),
        }
    }

    fn probe(
        fd: libc::c_int,
        out: &mut impl Write,
        ask_cell: bool,
    ) -> io::Result<Option<(u32, u32)>> {
        let Some(_signals) = SignalMask::during_probe() else {
            return Ok(None);
        };
        let mut original = MaybeUninit::<libc::termios>::uninit();
        if unsafe { libc::tcgetattr(fd, original.as_mut_ptr()) } != 0 {
            return Ok(None);
        }
        let original = unsafe { original.assume_init() };
        let mut mode = original;
        mode.c_lflag &= !(libc::ICANON | libc::ECHO);
        mode.c_cc[libc::VMIN] = 0;
        mode.c_cc[libc::VTIME] = 0;
        if unsafe { libc::tcsetattr(fd, libc::TCSANOW, &mode) } != 0 {
            return Ok(None);
        }
        let _mode = InputMode(fd, original);
        if ready(fd, 0) {
            return Ok(None);
        }

        if read_reply(fd, out, QUERY, b'c', da_features)? != Some(true) {
            return Ok(None);
        }
        let cell = if ask_cell {
            read_reply(fd, out, b"\x1b[16t", b't', cell_dimensions)?
        } else {
            None
        };
        Ok(Some(cell.unwrap_or((6, 12))))
    }

    fn read_reply<T>(
        fd: libc::c_int,
        out: &mut impl Write,
        query: &[u8],
        terminator: u8,
        parse: impl Fn(&[u8]) -> Option<T>,
    ) -> io::Result<Option<T>> {
        out.write_all(query)?;
        out.flush()?;
        let deadline = Instant::now() + TIMEOUT;
        let mut reply = [0_u8; 64];
        for index in 0..reply.len() {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() || !ready(fd, remaining.as_millis() as i32 + 1) {
                break;
            }
            if unsafe { libc::read(fd, reply[index..].as_mut_ptr().cast(), 1) } != 1 {
                break;
            }
            if reply[index] == terminator {
                return Ok(parse(&reply[..=index]));
            }
        }
        Ok(None)
    }
}

#[cfg(windows)]
mod platform {
    use super::*;
    use std::{ffi::c_void, os::windows::io::AsRawHandle};

    type Handle = *mut c_void;
    const VT_OUTPUT: u32 = 0x0005;
    const KEY_EVENT: u16 = 1;

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct InputRecord {
        event: u16,
        padding: u16,
        key_down: i32,
        repeat: u16,
        virtual_key: u16,
        scan_code: u16,
        character: u16,
        control_state: u32,
    }

    #[repr(C)]
    #[derive(Default)]
    struct ScreenInfo {
        size: [i16; 2],
        cursor: [i16; 2],
        attributes: u16,
        window: [i16; 4],
        maximum: [i16; 2],
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetConsoleMode(handle: Handle, mode: *mut u32) -> i32;
        fn SetConsoleMode(handle: Handle, mode: u32) -> i32;
        fn GetConsoleWindow() -> Handle;
        fn GetConsoleScreenBufferInfo(handle: Handle, info: *mut ScreenInfo) -> i32;
        fn PeekConsoleInputW(
            handle: Handle,
            records: *mut InputRecord,
            len: u32,
            count: *mut u32,
        ) -> i32;
        fn ReadConsoleInputW(
            handle: Handle,
            records: *mut InputRecord,
            len: u32,
            count: *mut u32,
        ) -> i32;
    }

    #[link(name = "user32")]
    extern "system" {
        fn IsWindowVisible(window: Handle) -> i32;
    }

    #[cfg(feature = "embedded-cnn")]
    pub(super) fn progress_columns() -> Option<usize> {
        let mut info = ScreenInfo::default();
        if unsafe { GetConsoleScreenBufferInfo(io::stderr().as_raw_handle(), &mut info) } == 0 {
            return None;
        }
        let width = i32::from(info.window[2]) - i32::from(info.window[0]) + 1;
        usize::try_from(width).ok().filter(|&width| width > 0)
    }

    struct OutputMode(Handle, u32);

    impl Drop for OutputMode {
        fn drop(&mut self) {
            unsafe { SetConsoleMode(self.0, self.1) };
        }
    }

    pub fn show(out: &mut impl Write) -> io::Result<bool> {
        // An invisible ConPTY can answer for an unrelated front end. Require
        // Windows Terminal in that case, then check the active console's DA1.
        if std::env::var_os("WT_SESSION").is_none()
            && unsafe { IsWindowVisible(GetConsoleWindow()) } == 0
        {
            return Ok(false);
        }
        let input = io::stdin().as_raw_handle();
        let output = io::stdout().as_raw_handle();
        let mut info = ScreenInfo::default();
        if unsafe { GetConsoleScreenBufferInfo(output, &mut info) } == 0 {
            return Ok(false);
        }
        let width = i32::from(info.window[2]) - i32::from(info.window[0]) + 1;
        let height = i32::from(info.window[3]) - i32::from(info.window[1]) + 1;
        let columns = width.max(0) as u32;
        let rows = height.max(0) as u32;
        if columns < 20 || rows <= GRAPHIC_MARGIN_ROWS {
            return Ok(false);
        }
        let mut mode = 0;
        if unsafe { GetConsoleMode(output, &mut mode) } == 0
            || unsafe { SetConsoleMode(output, mode | VT_OUTPUT) } == 0
        {
            return Ok(false);
        }
        let _mode = OutputMode(output, mode);
        if query_reply(input, out, QUERY, b'c', da_features)? != Some(true) {
            return Ok(false);
        }
        // SIXEL uses the terminal's virtual pixel size. A text column is
        // not a fixed number of SIXEL pixels across terminal emulators.
        let (cell_width, cell_height) =
            query_reply(input, out, b"\x1b[16t", b't', cell_dimensions)?.unwrap_or((6, 12));
        let width = columns * cell_width;
        let height = rows.saturating_sub(GRAPHIC_MARGIN_ROWS) * cell_height;
        match image(width, height) {
            Some(frame) => draw(out, frame),
            None => Ok(false),
        }
    }

    fn peek(input: Handle, records: &mut [InputRecord]) -> Option<usize> {
        let mut count = 0;
        let ok = unsafe {
            PeekConsoleInputW(
                input,
                records.as_mut_ptr(),
                records.len() as u32,
                &mut count,
            )
        };
        (ok != 0).then_some(count as usize)
    }

    fn keypress(record: &InputRecord) -> bool {
        record.event == KEY_EVENT
            && record.key_down != 0
            && (record.character != 0 || record.virtual_key != 0)
    }

    fn query_reply<T>(
        input: Handle,
        out: &mut impl Write,
        query: &[u8],
        terminator: u8,
        parse: impl Fn(&[u8]) -> Option<T>,
    ) -> io::Result<Option<T>> {
        let mut records = [InputRecord::default(); 96];
        let Some(count) = peek(input, &mut records) else {
            return Ok(None);
        };
        if count == records.len() || records[..count].iter().any(keypress) {
            return Ok(None);
        }

        out.write_all(query)?;
        out.flush()?;
        let deadline = Instant::now() + TIMEOUT;
        while Instant::now() < deadline {
            let Some(count) = peek(input, &mut records) else {
                return Ok(None);
            };
            let mut reply = Vec::new();
            for (index, record) in records[..count]
                .iter()
                .enumerate()
                .filter(|(_, r)| keypress(r))
            {
                let Ok(byte) = u8::try_from(record.character) else {
                    break;
                };
                reply.push(byte);
                if byte == terminator {
                    if let Some(value) = parse(&reply) {
                        // Consume only through the verified reply. Leave any
                        // later keys queued for the invoking shell.
                        let mut taken = 0;
                        let ok = unsafe {
                            ReadConsoleInputW(
                                input,
                                records.as_mut_ptr(),
                                (index + 1) as u32,
                                &mut taken,
                            )
                        };
                        return Ok((ok != 0 && taken as usize == index + 1).then_some(value));
                    }
                    break;
                }
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        Ok(None)
    }
}

#[cfg(not(any(windows, target_os = "linux")))]
mod platform {
    use super::*;
    pub fn show(_: &mut impl Write) -> io::Result<bool> {
        Ok(false)
    }
}
