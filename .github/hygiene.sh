#!/bin/sh
# Fails when a tracked file names somebody's own cloud account: an AWS account id, a resource id,
# an access key, a CLI profile, or a bucket. Examples use 000000000000, my-profile, and my-bucket.
set -eu
cd "$(dirname "$0")/.."
edge='[^0-9A-Za-z._]'
bad="(^|$edge)[0-9]{12}($edge|\\.dkr\\.|\$)"
bad="$bad|(^|$edge)(i|ami|vpc|subnet|sg|eni|vol|snap|igw|rtb|nat|eipalloc|fs|key)-([0-9a-f]{8}|[0-9a-f]{17})($edge|\$)"
bad="$bad|(AKIA|ASIA|AROA|AIDA)[0-9A-Z]{16}"
bad="$bad|(AWS_PROFILE=|aws-profile[ =]|aws .*--profile[ =])\"?[A-Za-z0-9]"
bad="$bad|s3://[a-z0-9]|[a-z0-9-]\\.s3[a-z0-9.-]*\\.amazonaws\\.com"
found=$(git grep -nIE "$bad" -- . ':!Cargo.lock' ':!.github/hygiene.sh' |
  sed -E 's/0{12}|123456789012//g; s#s3://(my-|bucket|attacker)##g; s/my-[a-z-]*\.s3[.-]//g; s/(PROFILE=|profile[ =])"?my-//g' |
  grep -E "$bad" || true)
if [ -n "$found" ]; then
  echo "$found"
  echo "::error::these lines name a cloud account, resource, key, profile, or bucket. Use a placeholder."
  exit 1
fi
echo "Tracked files name no cloud account, resource, key, profile, or bucket."
