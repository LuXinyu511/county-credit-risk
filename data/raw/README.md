# Raw data (not in the repository)

Put the files below in this folder, rename them as shown in the left column, then run `bash run_all.sh` from the repository root.

| File name | Contents | Source |
| --- | --- | --- |
| `county_db_v202603.xlsx` | China county database v202603 (repaired version), 2000–2024, 83 variables, in raw, linearly interpolated and ARIMA versions | 马克数据网 (third-party compilation; obtain separately, no redistribution) |
| `fyp_exit.xlsx` | County coal-mine closure records, 2016–2025. Note: the `capacity` column is actually the number of mines closed, and `close_num` is actually the capacity closed (10,000 t/yr) | Thesis team, from provincial mine-closure notices |
| `coal_capacity_adjusted.xlsx` | County coal-mine capacity (`结果_已调整`, adjusted results) and details of notice-based adjustments (applied / to be verified) | Thesis team, from National Energy Administration notices on producing mines |
| `fyp_env_panel.xlsx` | County environmental panel, 2014–2020: PM2.5, wind speed, precipitation, SO₂ and treatment variables | Thesis team |
| `fyp_econ_panel.xlsx` | County economic panel, 2014–2021, and treatment variables | Thesis team |
| `env_raw.xlsx` | Raw environmental variables: SO₂ (raw / linearly filled), PM2.5, mean wind speed, precipitation | Thesis team |
