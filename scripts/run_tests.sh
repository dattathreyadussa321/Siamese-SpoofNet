#!/bin/sh
set -eu
docker compose --profile test run --rm tests
