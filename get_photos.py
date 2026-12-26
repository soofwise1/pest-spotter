# Download the pest photos listed in pests.csv.
import csv
import os
from urllib.request import urlretrieve

site = "https://inaturalist-open-data.s3.amazonaws.com/photos/"

# 1. Read the list
file = open("pests.csv")
rows = list(csv.DictReader(file))
print("Photos to get:", len(rows))

# 2. Go through it one photo at a time
count = 0
for row in rows:
    folder = "photos/" + row["group"] + "/" + row["label"]
    os.makedirs(folder, exist_ok=True)

    # Download under a temporary name first, so a stopped download
    # never leaves a broken photo behind.
    path = folder + "/" + row["photo_id"] + ".jpg"
    if not os.path.exists(path):
        urlretrieve(site + row["photo_id"] + "/medium." + row["ext"], "download.tmp")
        os.replace("download.tmp", path)

    count = count + 1
    if count % 100 == 0:
        print("Done:", count)

print("Finished!")
