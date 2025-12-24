#!/bin/bash

# ==============================================================================
# ActionFormer Code Formatting Script
# One-click formatting for Python, YAML, TOML, and Markdown.
# ==============================================================================

# Exit on error
set -e

echo "🎨 Starting project-wide formatting..."

# 1. Format Python code using Ruff
if command -v uv >/dev/null 2>&1; then
    echo "🐍 Formatting Python (Ruff)..."
    uv run ruff format .
else
    echo "⚠️  uv not found, skipping Python formatting or try using local ruff."
fi

# 2. Format YAML and Markdown using Prettier
if command -v npx >/dev/null 2>&1; then
    echo "📝 Formatting YAML & Markdown (Prettier)..."
    npx -y prettier --write "**/*.{md,yaml,yml}" --ignore-path .gitignore
else
    echo "⚠️  npx not found, skipping Prettier formatting."
fi

# 3. Format TOML using Taplo
if command -v npx >/dev/null 2>&1; then
    echo "⚙️  Formatting TOML (Taplo)..."
    npx -y @taplo/cli fmt pyproject.toml
else
    echo "⚠️  npx not found, skipping TOML formatting."
fi

echo "------------------------------------------------------------"
echo "✨ All files formatted successfully!"
echo "------------------------------------------------------------"
