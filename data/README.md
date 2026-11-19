# Data

All files are unmodified downloads from NOAA (file headers kept).

| File | Content | Columns | Period |
|---|---|---|---|
| `co2_mm_mlo.txt` | Mauna Loa monthly mean CO₂ dry-air mole fraction (ppm, WMO X2019 scale) | year, month, decimal date, monthly average, de-seasonalized, number of days, std of days, uncertainty of monthly mean | Mar 1958 – Sep 2026 |
| `co2_gr_mlo.txt` | Mauna Loa annual mean growth rate (ppm/yr), increase from 1 Jan to 31 Dec | year, annual increase, uncertainty | 1959–2025 |
| `RONI.ascii.txt` | Relative Oceanic Niño Index (°C), 3-month running mean of the relative Niño-3.4 SST anomaly (ERSSTv6, 1991–2020 base) | SEAS (3-month season), YR, ANOM | DJF 1950 – ASO 2026 |

**Processing:** each RONI season is assigned to its centre month (DJF → January, JFM → February, …). The analysis period is January 1960 – December 2025; the RONI forecast in Part G uses data up to ASO 2026. The CO₂ record has no missing months in this period.

**Notes:** Mauna Loa measurements were suspended on 29 Nov 2022 after the volcanic eruption; data from December 2022 to 4 July 2023 come from the Maunakea Observatories, about 21 miles north. RONI has been NOAA's official ENSO monitoring index since NWS Public Information Statement 26-05.

**Sources:**
- NOAA Global Monitoring Laboratory, Trends in Atmospheric Carbon Dioxide: https://gml.noaa.gov/ccgg/trends/data.html. Data from March 1958 to April 1974 were obtained by C. David Keeling (Scripps Institution of Oceanography). Follow NOAA's citation guidelines in the file headers.
- NOAA Climate Prediction Center, ENSO indices: https://www.cpc.ncep.noaa.gov/data/indices/RONI.ascii.txt
