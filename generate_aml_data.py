"""
AML Synthetic Data Generator
Generates transactions and entities tables for 01_aml_network_analysis.py

Tables produced (saved as Parquet):
  output/txns.parquet     — transactions
  output/entities.parquet — entities

Schema
------
transactions:
  txn_id         : str   unique transaction ID
  originator_id  : str   sender entity_id
  beneficiary_id : str   receiver entity_id
  txn_amount     : float

entities:
  entity_id      : str
  name           : str
  entity_type    : str   'Person' | 'Company'
  address        : str   (nullable — shared across synthetic-ID clusters)
  email_addr     : str   (nullable — shared across synthetic-ID clusters)
  phone_number   : str   (nullable — shared across synthetic-ID clusters)
  risk_score     : float 0.0–1.0  (PEPs carry 0.8–1.0)

Embedded AML patterns
---------------------
1. Synthetic Identity  – clusters of persons sharing ≥1 attribute
2. Structuring/Smurfing – motif (a)->(b)->(c)<-(f)<-(d), (c)->(g:Company)
                          each leg < $10k, combined > $10k
3. Round-tripping      – 4-node cycles a->b->c->d->a
4. Risk Propagation    – PEPs (risk_score ≥ 0.8) connected to normal entities
"""

import os
import random
import uuid

import numpy as np
import pandas as pd
from faker import Faker

# ── reproducibility ────────────────────────────────────────────────────────────
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
fake = Faker()
Faker.seed(SEED)

# ── size knobs ─────────────────────────────────────────────────────────────────
N_PERSONS   = 5_000   # regular person entities
N_COMPANIES = 200     # company entities  (IDs start at 10_000_001)
N_RANDOM_TXNS = 60_000  # background transactions

# pattern counts
N_SYNTH_ID_CLUSTERS    = 60   # each cluster = 2–4 persons sharing ≥1 attribute
N_STRUCTURING_PATTERNS = 150  # each = one (a,b,c,d,f,g) chain pair
N_ROUNDTRIP_PATTERNS   = 100  # each = one 4-node cycle
N_PEP_ENTITIES         = 30   # politically exposed persons

OUT_DIR = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(OUT_DIR, exist_ok=True)


# ══════════════════════════════════════════════════════════════════════════════
# 1.  ENTITIES
# ══════════════════════════════════════════════════════════════════════════════

def make_phone():
    return fake.numerify("###-###-####")

def make_persons(n):
    rows = []
    for i in range(1, n + 1):
        rows.append({
            "entity_id":    str(i),
            "name":         fake.name(),
            "entity_type":  "Person",
            "address":      fake.street_address(),
            "email_addr":   fake.email(),
            "phone_number": make_phone(),
            "risk_score":   round(random.uniform(0.0, 0.15), 4),
        })
    return rows

def make_companies(n, id_start=10_000_001):
    rows = []
    for i in range(n):
        rows.append({
            "entity_id":    str(id_start + i),
            "name":         fake.company(),
            "entity_type":  "Company",
            "address":      fake.street_address(),
            "email_addr":   fake.company_email(),
            "phone_number": make_phone(),
            "risk_score":   round(random.uniform(0.0, 0.1), 4),
        })
    return rows


print("Generating base entities…")
persons_raw   = make_persons(N_PERSONS)
companies_raw = make_companies(N_COMPANIES)

entities_df = pd.DataFrame(persons_raw + companies_raw)

# ── 1a. Assign PEP risk scores ──────────────────────────────────────────────
pep_indices = random.sample(range(N_PERSONS), N_PEP_ENTITIES)
for idx in pep_indices:
    entities_df.loc[idx, "risk_score"] = round(random.uniform(0.8, 1.0), 4)

# ── 1b. Synthetic Identity clusters ─────────────────────────────────────────
# Pick groups of 2–4 persons and make them share 1–3 attributes
shared_addresses = [fake.street_address() for _ in range(N_SYNTH_ID_CLUSTERS)]
shared_emails    = [fake.email()          for _ in range(N_SYNTH_ID_CLUSTERS)]
shared_phones    = [make_phone()          for _ in range(N_SYNTH_ID_CLUSTERS)]

synth_person_ids = []  # track all persons in synth clusters
cluster_size_pool = [2, 2, 3, 3, 4]

person_indices = list(range(N_PERSONS))
used_in_cluster = set()

for c in range(N_SYNTH_ID_CLUSTERS):
    size = random.choice(cluster_size_pool)
    candidates = [p for p in person_indices if p not in used_in_cluster]
    if len(candidates) < size:
        break
    cluster = random.sample(candidates, size)
    used_in_cluster.update(cluster)
    synth_person_ids.extend(cluster)

    # choose which attributes to share (at least 1)
    share_addr  = random.random() < 0.6
    share_email = random.random() < 0.6
    share_phone = random.random() < 0.5
    if not (share_addr or share_email or share_phone):
        share_addr = True   # guarantee at least one

    for p in cluster:
        if share_addr:
            entities_df.loc[p, "address"]      = shared_addresses[c]
        if share_email:
            entities_df.loc[p, "email_addr"]   = shared_emails[c]
        if share_phone:
            entities_df.loc[p, "phone_number"] = shared_phones[c]

# Sprinkle some nulls in attributes (realistic data quality)
null_frac = 0.05
for col in ["address", "email_addr", "phone_number"]:
    null_mask = np.random.rand(len(entities_df)) < null_frac
    entities_df.loc[null_mask & (entities_df["entity_type"] == "Person"), col] = None

print(f"  {len(entities_df)} entities  ({N_PERSONS} persons, {N_COMPANIES} companies, {N_PEP_ENTITIES} PEPs)")


# ══════════════════════════════════════════════════════════════════════════════
# 2.  TRANSACTIONS
# ══════════════════════════════════════════════════════════════════════════════

all_person_ids  = entities_df[entities_df["entity_type"] == "Person"]["entity_id"].tolist()
all_company_ids = entities_df[entities_df["entity_type"] == "Company"]["entity_id"].tolist()
all_entity_ids  = entities_df["entity_id"].tolist()
pep_ids = [all_person_ids[i] for i in pep_indices]

txn_rows = []
txn_id_counter = [1]

def new_txn(orig, bene, amount):
    tid = f"TXN{txn_id_counter[0]:08d}"
    txn_id_counter[0] += 1
    txn_rows.append({
        "txn_id":         tid,
        "originator_id":  str(orig),
        "beneficiary_id": str(bene),
        "txn_amount":     round(float(amount), 2),
    })
    return tid

# ── 2a. Background random transactions ──────────────────────────────────────
print("Generating background transactions…")
for _ in range(N_RANDOM_TXNS):
    orig = random.choice(all_person_ids)
    bene = random.choice(all_entity_ids)
    while bene == orig:
        bene = random.choice(all_entity_ids)
    amount = round(np.random.lognormal(mean=7.5, sigma=1.5), 2)  # ~$1,800 median
    new_txn(orig, bene, amount)

# ── 2b. Structuring / Smurfing patterns ─────────────────────────────────────
# Motif: (a)->(b)->(c); (d)->(f)->(c); (c)->(g:Company)
# Constraint: each individual txn < $10k, but two c->g flows sum > $10k
print("Embedding structuring patterns…")
used_struct = set()
struct_count = 0

for _ in range(N_STRUCTURING_PATTERNS * 5):  # over-sample, stop early
    if struct_count >= N_STRUCTURING_PATTERNS:
        break
    pool = [p for p in all_person_ids if p not in used_struct]
    if len(pool) < 5:
        break
    a, b, c, d, f_ = random.sample(pool, 5)
    g = random.choice(all_company_ids)

    leg = round(random.uniform(3_000, 9_999), 2)   # each leg < 10k
    new_txn(a,  b,  leg * random.uniform(1.0, 1.2))
    new_txn(b,  c,  leg)
    new_txn(d,  f_, leg * random.uniform(1.0, 1.2))
    new_txn(f_, c,  leg)
    # Two c->g payments that together exceed 10k
    half = round(leg / 2 + random.uniform(500, 2_000), 2)
    new_txn(c, g, half)       # graph1.e6
    new_txn(c, g, half + 100) # graph2.e6  (graph1.e6 + graph2.e6 > 10k)

    used_struct.update([a, b, c, d, f_])
    struct_count += 1

print(f"  {struct_count} structuring chains embedded")

# ── 2c. Round-trip patterns ──────────────────────────────────────────────────
# Motif: (a)->(b)->(c)->(d)->(a)
print("Embedding round-trip patterns…")
used_rt = set()
rt_count = 0

for _ in range(N_ROUNDTRIP_PATTERNS * 5):
    if rt_count >= N_ROUNDTRIP_PATTERNS:
        break
    pool = [p for p in all_person_ids if p not in used_rt]
    if len(pool) < 4:
        break
    a, b, c, d = random.sample(pool, 4)
    amt = round(random.uniform(500, 8_000), 2)
    new_txn(a, b, amt)
    new_txn(b, c, amt * random.uniform(0.9, 1.0))
    new_txn(c, d, amt * random.uniform(0.9, 1.0))
    new_txn(d, a, amt * random.uniform(0.9, 1.0))

    used_rt.update([a, b, c, d])
    rt_count += 1

print(f"  {rt_count} round-trip cycles embedded")

# ── 2d. PEP-connected transactions (risk propagation seed) ───────────────────
# Create multi-hop chains from each PEP so Pregel propagation (3 iterations,
# halving risk each hop) produces visible results:  PEP -> A -> B -> C
# Also add cross-links between neighbors to create a denser subgraph.
print("Embedding PEP risk-propagation chains…")

N_CHAINS_PER_PEP = 8        # outgoing chains per PEP
CHAIN_DEPTH      = 3        # hops per chain (matches Pregel maxIter=3)
N_DIRECT_TXNS_PER_PEP = 15  # additional direct PEP ↔ person transactions

pep_neighborhoods: dict[str, list[str]] = {}  # PEP → list of neighbor IDs

for pep_id in pep_ids:
    neighborhood = set()

    # ── multi-hop chains: PEP → hop1 → hop2 → hop3 ──────────────────────
    for _ in range(N_CHAINS_PER_PEP):
        prev = pep_id
        chain_amt = round(random.uniform(5_000, 80_000), 2)
        for depth in range(CHAIN_DEPTH):
            nxt = random.choice(all_person_ids)
            while nxt == prev or nxt in pep_ids:
                nxt = random.choice(all_person_ids)
            # amount decays along the chain (realistic layering)
            leg_amt = round(chain_amt * random.uniform(0.4, 0.9), 2)
            new_txn(prev, nxt, leg_amt)
            chain_amt = leg_amt
            neighborhood.add(nxt)
            prev = nxt

    # ── extra direct transactions (both directions) ──────────────────────
    for _ in range(N_DIRECT_TXNS_PER_PEP):
        other = random.choice(all_person_ids)
        while other == pep_id:
            other = random.choice(all_person_ids)
        amt = round(random.uniform(1_000, 50_000), 2)
        if random.random() < 0.5:
            new_txn(pep_id, other, amt)
        else:
            new_txn(other, pep_id, amt)
        neighborhood.add(other)

    pep_neighborhoods[pep_id] = list(neighborhood)

# ── cross-links between PEP neighbors (inter-customer density) ───────────
# Entities that transact with the same PEP also transact with each other,
# creating a denser cluster where risk propagation is clearly visible.
print("Adding inter-customer transactions in PEP neighborhoods…")
cross_link_count = 0
for pep_id, neighbors in pep_neighborhoods.items():
    if len(neighbors) < 2:
        continue
    n_cross = min(len(neighbors) * 2, 40)  # scale with neighborhood size
    for _ in range(n_cross):
        a, b = random.sample(neighbors, 2)
        amt = round(random.uniform(500, 30_000), 2)
        new_txn(a, b, amt)
        cross_link_count += 1

print(f"  {len(pep_ids)} PEPs × {N_CHAINS_PER_PEP} chains (depth {CHAIN_DEPTH}) + {N_DIRECT_TXNS_PER_PEP} direct txns each")
print(f"  {cross_link_count} inter-customer cross-links added")

txns_df = pd.DataFrame(txn_rows)
print(f"  {len(txns_df)} total transactions")


# ══════════════════════════════════════════════════════════════════════════════
# 3.  SAVE
# ══════════════════════════════════════════════════════════════════════════════

txns_path     = os.path.join(OUT_DIR, "txns.parquet")
entities_path = os.path.join(OUT_DIR, "entities.parquet")

txns_df.to_parquet(txns_path, index=False)
entities_df.to_parquet(entities_path, index=False)

print(f"\nSaved:")
print(f"  {txns_path}  ({len(txns_df):,} rows)")
print(f"  {entities_path}  ({len(entities_df):,} rows)")

# ── Quick schema preview ──────────────────────────────────────────────────────
print("\n--- transactions sample ---")
print(txns_df.head(3).to_string(index=False))
print("\n--- entities sample ---")
print(entities_df.head(3).to_string(index=False))

print("""
Next steps in Databricks
------------------------
1. Upload output/txns.parquet and output/entities.parquet to DBFS or S3.
2. In config/aml_config.py, replace the S3 load lines with your DBFS path, e.g.:
     spark.read.format("parquet").load("dbfs:/FileStore/aml/txns.parquet")
3. Run 01_aml_network_analysis.py as normal.
""")