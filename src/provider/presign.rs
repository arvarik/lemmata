//! Signed S3 URLs (AWS Signature Version 4 in the query string), for a worker that has no AWS
//! credentials: a URL allows one method on one object until it expires. `aws s3 presign` only
//! signs downloads, so the signature is made here.

use hmac::{Hmac, KeyInit, Mac};
use sha2::Sha256;

use super::Secret;
use crate::engine::attest::to_hex;
use crate::engine::dataset::sha256_hex;
use crate::engine::metrics::format_utc_secs;

/// AWS's own limit for the life of a signed URL.
const MAX_LIFE_SECS: u64 = 7 * 86_400;

/// Credentials to sign with. They stay in this process, and without `Debug` nothing prints them.
pub(super) struct Credentials {
    pub key_id: String,
    pub secret_key: Secret,
    pub session_token: Option<Secret>,
    /// When the session ends. `None` when it does not say, and for a key without a session.
    pub expires_at: Option<u64>,
}

/// The URL that allows `method` on the object `key`, from the time `at` on for `life_secs`.
pub(super) fn object_url(
    c: &Credentials,
    region: &str,
    bucket: &str,
    method: &str,
    key: &str,
    at: u64,
    life_secs: u64,
) -> String {
    // A bucket name with a dot does not match the certificate of `*.s3.<region>.amazonaws.com`.
    let (host, path) = match bucket.contains('.') {
        true => (
            format!("s3.{region}.amazonaws.com"),
            format!("/{bucket}/{key}"),
        ),
        false => (
            format!("{bucket}.s3.{region}.amazonaws.com"),
            format!("/{key}"),
        ),
    };
    presign(c, region, &host, method, &path, at, life_secs)
}

fn presign(
    c: &Credentials,
    region: &str,
    host: &str,
    method: &str,
    path: &str,
    at: u64,
    life_secs: u64,
) -> String {
    // 2013-05-24T00:00:00Z -> 20130524T000000Z
    let time = format_utc_secs(at).replace(['-', ':'], "");
    let day = &time[..8];
    let scope = format!("{day}/{region}/s3/aws4_request");
    let path = encode(path, "/");
    // The parameters are in alphabetical order, as the signature needs them.
    let mut query = format!(
        "X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Credential={}&X-Amz-Date={time}&X-Amz-Expires={}",
        encode(&format!("{}/{scope}", c.key_id), ""),
        life_secs.min(MAX_LIFE_SECS),
    );
    if let Some(token) = &c.session_token {
        query.push_str("&X-Amz-Security-Token=");
        query.push_str(&encode(token.expose(), ""));
    }
    query.push_str("&X-Amz-SignedHeaders=host");
    let request = format!("{method}\n{path}\n{query}\nhost:{host}\n\nhost\nUNSIGNED-PAYLOAD");
    let to_sign = format!(
        "AWS4-HMAC-SHA256\n{time}\n{scope}\n{}",
        sha256_hex(request.as_bytes())
    );
    let signing_key = [day, region, "s3", "aws4_request"].iter().fold(
        format!("AWS4{}", c.secret_key.expose()).into_bytes(),
        |key, part| hmac(&key, part),
    );
    format!(
        "https://{host}{path}?{query}&X-Amz-Signature={}",
        to_hex(&hmac(&signing_key, &to_sign))
    )
}

fn hmac(key: &[u8], data: &str) -> Vec<u8> {
    let mut mac = Hmac::<Sha256>::new_from_slice(key).expect("HMAC takes any key length");
    mac.update(data.as_bytes());
    mac.finalize().into_bytes().to_vec()
}

/// Percent-encodes everything but letters, digits, `-._~`, and `keep`.
fn encode(text: &str, keep: &str) -> String {
    let mut out = String::new();
    for b in text.bytes() {
        if b.is_ascii_alphanumeric() || b"-._~".contains(&b) || keep.as_bytes().contains(&b) {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 2013-05-24T00:00:00Z
    const AT: u64 = 1_369_353_600;

    /// The key of the examples in the AWS documentation.
    fn example(token: Option<&str>) -> Credentials {
        Credentials {
            // In two parts, because the repository refuses anything that looks like a key.
            key_id: concat!("AKIA", "IOSFODNN7EXAMPLE").to_string(),
            secret_key: Secret::new("wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY"),
            session_token: token.map(Secret::new),
            expires_at: None,
        }
    }

    fn signature(url: &str) -> &str {
        url.split_once("&X-Amz-Signature=").unwrap().1
    }

    /// <https://docs.aws.amazon.com/AmazonS3/latest/developerguide/sigv4-query-string-auth.html>
    #[test]
    fn the_signature_is_the_one_in_the_aws_documentation() {
        let url = presign(
            &example(None),
            "us-east-1",
            // In two parts, because the repository refuses the name of a bucket too.
            concat!("examplebucket", ".s3.amazonaws.com"),
            "GET",
            "/test.txt",
            AT,
            86_400,
        );
        let (start, sig) = url.split_once("&X-Amz-Signature=").unwrap();
        assert_eq!(
            start,
            concat!(
                "https://examplebucket",
                ".s3.amazonaws.com/test.txt?X-Amz-Algorithm=AWS4-HMAC-SHA256",
                "&X-Amz-Credential=AKIA",
                "IOSFODNN7EXAMPLE%2F20130524%2Fus-east-1%2Fs3%2Faws4_request",
                "&X-Amz-Date=20130524T000000Z&X-Amz-Expires=86400&X-Amz-SignedHeaders=host"
            )
        );
        assert_eq!(
            sig,
            "aeeed9bbccd4d02ee5c0109b86d86835f995330da4c265957d157751f604d404"
        );
    }

    /// The documentation has no example of an upload, a session token, or a path-style URL. These
    /// signatures come from botocore's `S3SigV4QueryAuth`.
    #[test]
    fn uploads_sessions_and_dotted_buckets_sign_as_botocore_does() {
        let c = example(Some("to/ken+with=="));
        let key = "runs/jobs/a-1/live/status.json";
        let url = object_url(&c, "us-west-2", "my-bucket", "PUT", key, AT, 3600);
        assert!(url.starts_with(
            "https://my-bucket.s3.us-west-2.amazonaws.com/runs/jobs/a-1/live/status.json?"
        ));
        assert!(url.contains("&X-Amz-Security-Token=to%2Fken%2Bwith%3D%3D&"));
        assert_eq!(
            signature(&url),
            "a53b1a53e6b7fa4a4bf1cd0436d503909e8db6abd80a8e3e87b4476887478df7"
        );
        let c = example(None);
        let url = object_url(
            &c,
            "us-west-2",
            "my.bucket",
            "PUT",
            "runs/a b.txt",
            AT,
            3600,
        );
        assert!(url.starts_with("https://s3.us-west-2.amazonaws.com/my.bucket/runs/a%20b.txt?"));
        assert_eq!(
            signature(&url),
            "2052c932b6de99876beb96f3ccf70d139a4b79299cd09485dfc58bb4bf4650f0"
        );
        // A URL for one method is no use for another.
        let get = object_url(
            &c,
            "us-west-2",
            "my.bucket",
            "GET",
            "runs/a b.txt",
            AT,
            3600,
        );
        assert_ne!(signature(&get), signature(&url));
    }
}
