#!/usr/bin/env bash
# Deploy FraudSpotter to Railway
# Prerequisites: railway CLI installed (npm i -g @railway/cli)
set -euo pipefail

echo "FraudSpotter - Cloud Deployment"
echo "==================================="

# Build frontend
echo "Building frontend..."
cd frontend && npm ci && npm run build && cd ..

# Verify Railway CLI is available
if ! command -v railway >/dev/null 2>&1; then
  echo "Error: Railway CLI not found. Install with: npm i -g @railway/cli" >&2
  exit 1
fi

# Login to Railway if needed
if ! railway whoami >/dev/null 2>&1; then
  railway login
fi

# Deploy
railway up

echo "Deployed! Check railway.app dashboard for the public URL."
