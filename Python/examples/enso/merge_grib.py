import numpy as np
import xarray as xr


def clean_and_align_monthly(ds):
    if "valid_time" in ds.coords:
        # Get the underlying timestamp(s)
        vt_values = ds["valid_time"].values

        # Convert to numpy datetime64 object(s) scaled directly to Monthly ('M') precision
        # This strips out "12:00:00" or "31st day" artifacts and forces "1st of the month 00:00"
        if isinstance(vt_values, np.ndarray):
            monthly_times = vt_values.astype("datetime64[M]").astype(
                "datetime64[ns]"
            )
        else:
            monthly_times = np.datetime64(vt_values, "M").astype(
                "datetime64[ns]"
            )

        # Drop the original time coordinate
        ds = ds.drop_vars("time", errors="ignore")

        # Re-assign clean 'time' axis
        if ds["valid_time"].dims:
            ds = ds.swap_dims({"time": "valid_time"}).rename(
                {"valid_time": "time"}
            )
            ds["time"] = monthly_times
        else:
            ds = ds.expand_dims(time=[monthly_times])

    # Drop step coordinate to avoid conflicts
    ds = ds.drop_vars("step", errors="ignore")
    return ds


# Open using strict matching.
ds = xr.open_mfdataset(
    ["path_to_z.grib", "path_to_tp.grib"],
    engine="cfgrib",
    preprocess=clean_and_align_monthly,
    combine="by_coords",
    join="exact",  # Forces exact timestamp matching
    compat="no_conflicts",
)
