from idc_index import IDCClient

client = IDCClient()
mr = client.sql_query("""
    SELECT SeriesInstanceUID, SeriesDescription, series_size_MB
    FROM index
    WHERE collection_id = 'remind' AND PatientID = 'ReMIND-001' AND Modality = 'MR'
""")
print(mr)   # shows each MRI series and its size

client.download_from_selection(
    seriesInstanceUID=list(mr.SeriesInstanceUID),
    downloadDir=r"D:\Claude Access\Project Brain US reconstruction\Dataset\ReMIND_raw"
)