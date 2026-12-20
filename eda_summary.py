import csv
from collections import Counter

base = r"c:\Kaggle\petfinder-ai-fur-good\data"
states = {}
with open(f"{base}/state_labels.csv", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        states[r["StateID"]] = r["StateName"]

with open(f"{base}/train.csv", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

n = len(rows)
print(f"TOTAL PETS: {n:,}")

by_type = Counter(r["Type"] for r in rows)
print(f"Dogs: {by_type['1']:,} ({by_type['1']/n*100:.1f}%) | Cats: {by_type['2']:,} ({by_type['2']/n*100:.1f}%)")

by_speed = Counter(r["AdoptionSpeed"] for r in rows)
labels = {
    "0": "Same day",
    "1": "1-7 days",
    "2": "8-30 days",
    "3": "31-90 days",
    "4": "Not adopted >100 days",
}
print("\nADOPTION SPEED:")
for k in sorted(by_speed):
    print(f"  {k} ({labels[k]}): {by_speed[k]:,} ({by_speed[k]/n*100:.1f}%)")

print("\nCARE GAPS:")
for col in ["Vaccinated", "Dewormed", "Sterilized"]:
    c = Counter(r[col] for r in rows)
    print(f"  {col}: Yes={c['1']:,} | No={c['2']:,} ({c['2']/n*100:.1f}%) | Not sure={c['3']:,}")

hc = Counter(r["Health"] for r in rows)
print(f"  Health: Healthy={hc['1']:,} | Minor Injury={hc['2']:,} | Serious Injury={hc['3']:,}")

print("\nTOP 10 STATES (Total | Cats | Dogs | Slow >100d %):")
st_tot, st_cat, st_dog, st_slow = Counter(), Counter(), Counter(), Counter()
for r in rows:
    sn = states.get(r["State"], r["State"])
    st_tot[sn] += 1
    if r["Type"] == "2":
        st_cat[sn] += 1
    else:
        st_dog[sn] += 1
    if r["AdoptionSpeed"] == "4":
        st_slow[sn] += 1
for sn, cnt in st_tot.most_common(10):
    print(f"  {sn:18s}: {cnt:5,} | Cats={st_cat[sn]:4,} | Dogs={st_dog[sn]:4,} | Slow={st_slow[sn]/cnt*100:4.1f}%")

rescuers = Counter(r["RescuerID"] for r in rows)
print(f"\nUNIQUE RESCUERS: {len(rescuers):,}")
top10_sum = sum(v for _, v in rescuers.most_common(10))
print(f"Top 10 rescuers handle {top10_sum:,} pets ({top10_sum/n*100:.1f}% of all listings)")
print("Top 5 rescuer counts:", [v for _, v in rescuers.most_common(5)])
