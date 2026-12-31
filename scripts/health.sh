#!/bin/bash
set -euo pipefail
IFS= read -r key < /run/secrets/api_key
exec 3<>/dev/tcp/127.0.0.1/8368
printf 'GET /v1/models HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer %s\r\nConnection: close\r\n\r\n' "$key" >&3
IFS= read -r line <&3
[[ "$line" == HTTP/*" 200 "* ]]
