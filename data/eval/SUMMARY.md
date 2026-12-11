# Aether Code: before and after the Rust continued pretraining

| test | final (before) | rust-a (2k) | rust-b (16k) |
|---|---|---|---|
| Rust, 113 tasks x 10 samples (passing samples) | 10.0% | 10.4% | 9.9% |
| TypeScript/JS benchmark (pass@1, 25 tasks) | 9% | 16% | 19% |
| Angular/Nest frameworks (11 tasks) | 58% | 55% | 82% |
| Fill-in-the-middle, all 25 tasks | 9% | 13% | 13% |
| Fill-in-the-middle, 20 JS tasks only | 10% | 12% | 7% |
| Long context, needle at 1024 tokens | 50% | 33% | 17% |
| Long context, needle at 2048 tokens | 8% | 0% | 0% |
| Long context, needle at 4096 tokens | n/a | n/a | 17% |
| Long context, needle at 8192 tokens | n/a | n/a | 8% |
| Long context, needle at 12288 tokens | n/a | n/a | 0% |
| Long context, needle at 16000 tokens | n/a | n/a | 0% |
