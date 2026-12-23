//! 日志时间戳 `YYYY-MM-DD HH:MM:SS.mmm`（本地时间）。
//! 偏移取 POSIX TZ 串：`TZ` 环境变量 → /etc/localtime（TZif footer，如 `CST-8`）；取不到退 UTC。
//! 夏令时规则不实现：有 DST 的 TZ 串也只取标准时间偏移。

use std::sync::OnceLock;

fn local_offset() -> i64 {
    static OFF: OnceLock<i64> = OnceLock::new();
    *OFF.get_or_init(|| {
        if let Ok(tz) = std::env::var("TZ") {
            let tz = tz.trim();
            if !tz.is_empty() {
                if let Some(o) = tz_offset(tz) {
                    return o;
                }
                let p = format!("/usr/share/zoneinfo/{tz}");
                if let Some(o) = std::fs::read(p).ok().and_then(|b| tzif_offset(&b)) {
                    return o;
                }
            }
        }
        std::fs::read("/etc/localtime").ok().and_then(|b| tzif_offset(&b)).unwrap_or(0)
    })
}

/// TZif v2/v3 文件 → 末尾 footer 的 TZ 串（正文是二进制，只看最后一行 `\n<TZ 串>\n`）。
fn tzif_offset(b: &[u8]) -> Option<i64> {
    if !b.starts_with(b"TZif") {
        return None;
    }
    let t = b.strip_suffix(b"\n")?;
    let start = t.iter().rposition(|&c| c == b'\n')? + 1;
    tz_offset(std::str::from_utf8(&t[start..]).ok()?)
}

/// POSIX TZ 串（`CST-8`、`UTC0`、`EST5EDT,M3.2.0,M11.1.0`）→ UTC 偏移秒（东八区 = 28800）。
pub fn tz_offset(tz: &str) -> Option<i64> {
    let tz = tz.trim();
    let b = tz.as_bytes();
    let mut i = 0;
    if b.first() == Some(&b'<') {
        i = b.iter().position(|&c| c == b'>')? + 1;
    } else {
        while i < b.len() && b[i].is_ascii_alphabetic() {
            i += 1;
        }
    }
    if i == 0 || i >= b.len() {
        return None;
    }
    let sign: i64 = match b[i] {
        b'+' => {
            i += 1;
            1
        }
        b'-' => {
            i += 1;
            -1
        }
        _ => 1,
    };
    let (mut hh, mut mm, mut ss) = (0i64, 0i64, 0i64);
    for n in 0..3 {
        let start = i;
        while i < b.len() && b[i].is_ascii_digit() {
            i += 1;
        }
        if i == start {
            return None;
        }
        let v: i64 = tz[start..i].parse().ok()?;
        match n {
            0 => hh = v,
            1 => mm = v,
            _ => ss = v,
        }
        if b.get(i) != Some(&b':') {
            break;
        }
        i += 1;
    }
    // POSIX 的偏移是「加到本地时间得到 UTC」，取负才是 UTC→本地
    Some(-sign * (hh * 3600 + mm * 60 + ss))
}

/// epoch 秒 → (年, 月, 日, 时, 分, 秒)，公历换算（Howard Hinnant civil_from_days）。
fn civil(secs: i64) -> (i64, u32, u32, u32, u32, u32) {
    let days = secs.div_euclid(86400);
    let rem = secs.rem_euclid(86400);
    let z = days + 719468;
    let era = z.div_euclid(146097);
    let doe = z.rem_euclid(146097);
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    (y, m as u32, d as u32, (rem / 3600) as u32, (rem % 3600 / 60) as u32, (rem % 60) as u32)
}

fn fmt_local(secs: i64, ms: u32) -> String {
    let (y, mo, d, h, mi, s) = civil(secs);
    format!("{y:04}-{mo:02}-{d:02} {h:02}:{mi:02}:{s:02}.{ms:03}")
}

/// 当前本地时间戳，每条日志前缀。
pub fn stamp() -> String {
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default();
    fmt_local(now.as_secs() as i64 + local_offset(), now.subsec_millis())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tz_strings() {
        assert_eq!(tz_offset("CST-8"), Some(8 * 3600));
        assert_eq!(tz_offset("UTC0"), Some(0));
        assert_eq!(tz_offset("EST5EDT,M3.2.0,M11.1.0"), Some(-5 * 3600));
        assert_eq!(tz_offset("IST-5:30"), Some(5 * 3600 + 1800));
        assert_eq!(tz_offset("<+0330>-3:30"), Some(3 * 3600 + 1800));
        assert_eq!(tz_offset(""), None);
    }

    #[test]
    fn tzif_footer_survives_binary_body() {
        assert_eq!(tzif_offset(b"TZif2\xff\xfe\x00\x01\nCST-8\n"), Some(8 * 3600));
        assert_eq!(tzif_offset(b"TZif2\xff\xfe"), None);
    }

    #[test]
    fn civil_roundtrip() {
        assert_eq!(fmt_local(0, 0), "1970-01-01 00:00:00.000");
        assert_eq!(fmt_local(1_772_733_725, 7), "2026-03-05 18:02:05.007");
        assert_eq!(fmt_local(1_790_000_000, 999), "2026-09-21 14:13:20.999");
        // 闰日 / 跨年边界
        assert_eq!(fmt_local(1_709_164_800, 0), "2024-02-29 00:00:00.000");
        assert_eq!(fmt_local(1_767_225_599, 0), "2025-12-31 23:59:59.000");
        assert_eq!(fmt_local(1_767_225_600, 0), "2026-01-01 00:00:00.000");
    }
}
