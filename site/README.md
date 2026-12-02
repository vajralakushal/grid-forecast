# Results page

A one-page summary of the backtest, in the design of [kushalvajrala.com](https://kushalvajrala.com), where it will be published. Astro, built to static HTML; charts are SVG drawn at build time. Every number comes from `src/data/results.json`.

```bash
uv run python scripts/site_data.py   # from the repo root: numbers from data/backtests/
cd site && pnpm install && pnpm build   # or pnpm dev
```

The page uses the site's fonts (Literata, JetBrains Mono) and its footer animation, which are not in this repo. Without them it falls back to Georgia and no animation. To preview with them, copy `public/fonts/`, `public/glyph/`, and `public/favicon.svg` from the site's repo into `site/public/`.
