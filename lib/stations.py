"""
Helper functions to compute distance from stations to parcels
"""
import pandas as pd
import numpy as np
from scipy.spatial import cKDTree

AS_OF = pd.Timestamp("2026-10-31")  # status (open/closed/planned) is as of this date
FT_PER_MI = 5280.0
MAX_DIST_MI = 3.0  # the long distance table keeps stations within this radius

def parcel_station_distances(points, stations, max_mi=MAX_DIST_MI):
  """
  points: DataFrame with pin, x_ft, y_ft (one row per pin).
  Returns tuple of (long table of every station within max_mi, nearest station per pin).
  """
  # KD tree over station coords to help lookup
  tree = cKDTree(stations[["x_ft", "y_ft"]].to_numpy())
  xy = points[["x_ft", "y_ft"]].to_numpy()
  # find list of stations within radius
  near = tree.query_ball_point(xy, r=max_mi * FT_PER_MI)
  rows = np.repeat(np.arange(len(points)), [len(n) for n in near])
  cols = np.concatenate([np.asarray(n, dtype=int) for n in near]) if len(rows) else np.array([], dtype=int)
  d = np.hypot(xy[rows, 0] - stations.x_ft.to_numpy()[cols], xy[rows, 1] - stations.y_ft.to_numpy()[cols])
  long = pd.DataFrame({"pin": points.pin.to_numpy()[rows], "station_id": stations.station_id.to_numpy()[cols],
                        "dist_ft": d.round(1), "dist_mi": (d / FT_PER_MI).round(4)})
  long = long.sort_values(["pin", "dist_ft", "station_id"]).reset_index(drop=True)
  dist, idx = tree.query(xy, k=1)
  nearest = pd.DataFrame({"pin": points.pin.to_numpy(),
                          "nearest_station_id": stations.station_id.to_numpy()[idx],
                          "nearest_station_dist_mi": (dist / FT_PER_MI).round(4),
                          "nearest_station_opening_date": stations.opening_date.to_numpy()[idx]})
  within1 = long[long.dist_mi <= 1.0].groupby("pin").size()
  nearest["n_stations_within_1mi"] = nearest.pin.map(within1).fillna(0).astype("int32")
  return long, nearest

def first_opening_within(pin_dist, stations, radius_mi):
  """Per pin, the earliest-opening station within radius_mi (any status, so a
  station that later closed still counts from its opening date).
  Returns pin, first_station_id, first_opening_date, first_station_dist_mi."""
  d = pin_dist[pin_dist.dist_mi <= radius_mi].merge(
      stations[["station_id", "opening_date"]], on="station_id")
  d = d.dropna(subset=["opening_date"]).sort_values(["pin", "opening_date", "dist_mi", "station_id"])
  first = d.drop_duplicates("pin")
  return first.rename(columns={"station_id": "first_station_id", "opening_date": "first_opening_date",
                                "dist_mi": "first_station_dist_mi"})[
      ["pin", "first_station_id", "first_opening_date", "first_station_dist_mi"]].reset_index(drop=True)
