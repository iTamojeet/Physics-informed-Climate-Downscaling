# Stage 1: Data Acquisition

Author: Tamojeet Pal, @iTamojeet

Downloads the three datasets used in the project and checks that the rainfall tiles are complete and consistent before anything is built on them.

## What it downloads

| Dataset | Source | Role | Status |
|---|---|---|---|
| CHIRPS v2 daily rainfall, 0.05 degree | Google Earth Engine, `UCSB-CHG/CHIRPS/DAILY` | Fine-scale truth and, once block-averaged, the coarse input | Complete: 2001-2022, 8035 days |
| SRTM elevation, averaged to 0.05 degree | Google Earth Engine, `USGS/SRTMGL1_003` | Terrain input | Complete |
| ERA5 hourly total precipitation, 0.25 degree | Copernicus CDS | Real coarse input for stage 6 | Not completed: requests stalled with read timeouts |

Region: longitude 82 to 92 E, latitude 20 to 28 N (eastern India, Bangladesh, Himalayan foothills). On the CHIRPS grid that is 200 columns by 160 rows.

## Scripts

- `download_data.py`: `python download_data.py dem`, `chirps` or `era5`. CHIRPS is requested in date ranges and each range is halved recursively whenever Earth Engine rejects it as too large, which is why the log shows many "too large, splitting" lines. Existing files are skipped, so an interrupted run resumes.
- `verify_chirps.py`: counts files, checks grid shapes, NaNs and value range.
- `diagnose_chirps.py`: checks tile origins, whether invalid pixels are a fixed pattern (the ocean) or random, and that the monthly rainfall cycle peaks in July, which confirms that sorted file order is chronological.

Requires `earthengine authenticate` once. For ERA5 you also need a CDS account, the ERA5 licence accepted, and `~/.cdsapirc`.

## Why CHIRPS

The truth must be finer than the input. IMD gridded rainfall is 0.25 degree, the same scale as the input, so it cannot play that role. CHIRPS is 0.05 degree, covers the region, and is easy to read through Earth Engine. Its limits are described in `docs/METHODOLOGY.md`: it is a satellite and gauge blend, not an independent measurement.

## Things found during verification

- 821 tiles hold exactly 8035 daily bands, the expected number for 2001-2022.
- Most tiles are 201 pixels wide instead of 200: an extra column on the east edge. All tiles share the same west and north origin, so stage 2 simply crops to 200 columns.
- Pixels come through as negative infinity in a fixed pattern covering 11.7 percent of the domain. This is the ocean, where CHIRPS has no data. It is not random missing data.
- The domain-mean rainfall by month peaks in July and is near zero in winter, which is the expected monsoon cycle and a useful check that the files are in time order.

## ERA5 status

The CDS requests accepted but then stalled on read timeouts, and the client's default retry behaviour (up to 500 attempts) kept it waiting for hours. No reported result uses ERA5. When resumed, only the test years 2019-2022 are needed. Note for later: ERA5 hourly precipitation is an accumulation over the preceding hour, and ERA5 grid nodes sit half a cell away from the 0.25 degree block centres (see stage 6).

## Outputs

`data/raw/chirps/*.tif`, `data/raw/srtm_0p05.tif` and `data/raw/era5/*.nc`. These are not committed to git.
