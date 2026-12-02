# pip install idc-index
from idc_index import IDCClient

client = IDCClient()

# 1. List all ultrasound series in ReMIND, with their sizes
us = client.sql_query("""
    SELECT PatientID, SeriesInstanceUID, SeriesDescription, series_size_MB
    FROM index
    WHERE collection_id = 'remind' AND Modality = 'US'
    ORDER BY PatientID
""")
print(len(us), "ultrasound series,", round(us.series_size_MB.sum() / 1024, 2), "GB total")
print(us.head(15))

# 2. Download the first 5 patients' ultrasound only
first5 = us.PatientID.unique()[:5]
sel = us[us.PatientID.isin(first5)]
client.download_from_selection(
    seriesInstanceUID=list(sel.SeriesInstanceUID),
    downloadDir=r"D:\Claude Access\Project Brain US reconstruction\Dataset\ReMIND_raw"
)