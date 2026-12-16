use std::cell::Cell;
use std::io::{self, IsTerminal, Write};
use std::time::Instant;

pub(crate) struct Progress {
    done: usize,
    steps: usize,
    start: Instant,
    terminal: bool,
    last_width: Cell<usize>,
}

impl Progress {
    pub(crate) fn new(steps: usize) -> Self {
        Self {
            done: 0,
            steps,
            start: Instant::now(),
            terminal: io::stderr().is_terminal(),
            last_width: Cell::new(0),
        }
    }

    pub(crate) fn show(&self, label: &str) {
        self.print(label, 0, 1);
    }

    pub(crate) fn done(&mut self) {
        self.done += 1;
    }

    pub(crate) fn poses(&self, done: usize, total: usize) {
        if done == total || (self.terminal && done * 10 / total != (done - 1) * 10 / total) {
            self.print(&format!("Scoring poses with three CNNs ({done}/{total})"), done, total);
        }
    }

    fn print(&self, label: &str, n: usize, total: usize) {
        let percent = (self.done * 100 + n * 100 / total) / self.steps;
        let width = if self.terminal {
            crate::splash::progress_columns().unwrap_or(80).saturating_sub(1)
        } else {
            usize::MAX
        };
        let length = (width / 4).clamp(1, 20);
        let filled = percent * length / 100;
        let bar = format!("{}<^>{}", "=".repeat(filled), "-".repeat(length - filled));
        let mut line = format!("[{bar}] {percent:>3}%  {label} ({:.1}s)", self.start.elapsed().as_secs_f64());
        line.truncate(width);
        let mut stderr = io::stderr().lock();
        if self.terminal {
            let padding = self.last_width.replace(line.len()).min(width).saturating_sub(line.len());
            let _ = write!(stderr, "\r{line}{:padding$}", "");
            if percent == 100 {
                let _ = writeln!(stderr);
                self.last_width.set(0);
            }
            let _ = stderr.flush();
        } else {
            let _ = writeln!(stderr, "{line}");
        }
    }
}

impl Drop for Progress {
    fn drop(&mut self) {
        if self.last_width.get() > 0 {
            let _ = writeln!(io::stderr().lock());
        }
    }
}
