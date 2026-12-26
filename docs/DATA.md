# Data sources

| Data | Source | How obtained |
|---|---|---|
| `examples/li-2017` geometry, power, sensor and calculated curves | P. Li, J. Ruan, D. Huang, Z. OuYang, L. Zhang, M. Long, M. Wei, *Analysis of Pressure Rise in a Closed Container Due to Internal Arcing*, Energies 10(3), 294 (2017), [doi:10.3390/en10030294](https://doi.org/10.3390/en10030294), CC BY 4.0 | curves digitised from the vector plots; power computed from digitised voltage and current. Changes: converted to SI units and resampled |
| `examples/tanaka-2008` geometry, power and pressure curve | S. Tanaka, T. Miyagi, T. Ohtaka, M. Iwata, T. Amakawa, Y. Goda, *Influence of Electrode Material on Pressure-rise due to Arc in a Closed Chamber*, IEEJ Trans. PE 128(12), 1561–1568 (2008), [doi:10.1541/ieejpes.128.1561](https://doi.org/10.1541/ieejpes.128.1561) | numbers read from a raster plot. No figure, text or PDF from the paper is included. Please cite the paper and check its terms before you redistribute the numbers |
| `reference/our_simulation.csv` | this project | OpenFOAM v2312 |

Digitised curves carry a reading error. For the Tanaka pressure curve the combined 95 % uncertainty of the comparison is 2.9 % for the peak,
4.2 % for the impulse and 2.9 % for the curve.

The value of `kp` was tuned with the earlier energy scheme (peak difference 0.5 %, the number shown in the video). The stored Li result was recalculated
with the case in this repository, which has the fix (0.6 %). `kp` was not tuned again.

The papers are not affiliated with this project.
