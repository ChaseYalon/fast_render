Times are Median, Mean
| Date | Version | Cold Time | Hot Time | Run Count | Corpus Version | Commit Hash|
| --- | --- | --- | --- | --- | --- | --- |
| 11/11/2026 | Baseline | 62.3554, 80.3881 | 61.3135, 79.7222 | 10 | 1 | 9dbe786 |
| 11/12/2026 | GPU Pipelining | 36.2710, 51.8689 | 36.0994, 52.3915 | 10 | 1 | 6462713 |
| 11/13/2026 | Vec to Arc | 24.9793, 31.0226 | 25.5402, 31.6835 | 10 | 1 | e14ab07|
| 11/15/2026 | Encoding and Decoding on GPU |  13.2398, 14.9545 |  12.0055, 14.3769 | 10 | 1 | 4c13755 | 
| 11/28/2026 | Cost model and other infrastructure stuff | 15.3988, 17.7095 | 15.5701, 17.7399 | 10 | 1 | 2b7c86c |
| 11/28/2026 | Optimization: Move trim nodes earlier in linear sequences | 13.9130, 16.0975 | 13.8935, 16.1615 | 10 | 1 | c56ba1b |
| 11/28/2026 | Optimization: Combine adjacent nodes (will help on large sizes) | 16.0470, 17.1612 | 15.7473, 16.9459 | 10 | 1 | fc50057 | 
| 11/28/2026 | Cost model and other infrastructure stuff | 40.1719, 70.5843 | 40.2321, 70.4607 | 10 | 2 | 2b7c86c |
| 11/28/2026 | Optimization: Move trim nodes earlier in linear sequences | 36.2028, 67.4241 | 36.6893, 67.0588 | 10 | 2 | c56ba1b |
| 11/28/2026 | Optimization: Combine adjacent nodes (will help on large sizes) | 36.3326, 66.2557 | 37.8080, 66.7278 | 10 | 2 | fc50057 |
| 11/30/2026 | Crop runs on GPU | 37.0186, 68.7952 | 36.7338, 68.8175 | 10 | 2 | 1273f87 |
| 12/2/2026 | Fuse adjacent GPU nodes to skip PCIe transfers | 5.3499, 7.4116 | 5.3627, 7.4110 | 10 | 2 | uncommitted |
