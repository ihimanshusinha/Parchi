#!/bin/sh
# Vercel build: copy the static site to dist/ and inject the backend URL.
set -e
rm -rf dist && mkdir -p dist
cp index.html styles.css app.js sample-slip.jpg dist/
if [ -n "$PARCHI_API_URL" ]; then
  printf 'window.PARCHI_API_URL = "%s";\n' "$PARCHI_API_URL" > dist/config.js
  echo "Backend URL set to $PARCHI_API_URL"
else
  cp config.js dist/config.js
  echo "WARNING: PARCHI_API_URL not set - frontend will call its own origin"
fi
