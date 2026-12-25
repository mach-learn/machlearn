# MachLearn website

The project site, built with SvelteKit and prerendered to static files for
GitHub Pages at <https://mach-learn.github.io/machlearn/>.

```sh
npm install
npm run dev      # http://localhost:5173/machlearn/
npm run check    # type-check
npm run build    # writes build/
```

- Example pages are generated from `../examples/*.rs` and `../examples/README.md`.
- Guide and home snippets live in `src/lib/snippets/`.
- The Iris chart reads `src/lib/data/iris-runs.json`. Regenerate it from the
  repository root after changing the split or the random forest:

  ```sh
  cargo run --release --manifest-path website/data-gen/Cargo.toml
  ```

Pushing to `main` deploys through `.github/workflows/pages.yml`.
