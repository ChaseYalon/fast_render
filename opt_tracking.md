Times are Median, Mean
| Date | Version | Cold Time | Hot Time | Run Count | Corpus Version | Commit Hash|
| --- | --- | --- | --- | --- | --- | --- |
| 11/11/2026 | Baseline | 230.0841, 380.0105 | 227.8432, 375.2461 | 10 | 2 | 9dbe786 |
| 11/12/2026 | GPU Pipelining | 164.5684, 248.3969 | 163.4949, 250.8240 | 10 | 2 | 6462713 |
| 11/13/2026 | Vec to Arc | 86.4088, 153.3898 | 88.9990, 163.5379 | 10 | 2 | e14ab07 |
| 11/15/2026 | Encoding and Decoding on GPU | 46.4601, 80.4228 | 44.2242, 82.5192 | 10 | 2 | 4c13755 |
| 11/27/2026 | Cost model and other infrastructure stuff | 40.1719, 70.5843 | 40.2321, 70.4607 | 10 | 2 | 2b7c86c |
| 11/28/2026 | Optimization: Move trim nodes earlier in linear sequences | 36.2028, 67.4241 | 36.6893, 67.0588 | 10 | 2 | c56ba1b |
| 11/28/2026 | Optimization: Combine adjacent nodes (will help on large sizes) | 36.3326, 66.2557 | 37.8080, 66.7278 | 10 | 2 | fc50057 |
| 11/30/2026 | Crop runs on GPU | 37.0186, 68.7952 | 36.7338, 68.8175 | 10 | 2 | 1273f87 |
| 12/2/2026 | Fuse adjacent GPU nodes to skip PCIe transfers | 11.8498, 22.3293 | 11.7469, 22.4876 | 10 | 2 | ea0ec90 |
| 12/3/2026 | Threaded render, seek to first needed frame, parallel decode | 11.0267, 19.9326 | 11.0373, 19.8249 | 10 | 2 | uncommitted |
