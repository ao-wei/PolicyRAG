#!/usr/bin/env bash
set -euo pipefail

ingest-worker ingest-dataset --dataset duretrieval --collection policy_chunks_duretrieval --data-path ./data/datasets/duretrieval --split dev
ingest-worker eval-retrieval-only --dataset duretrieval --collection policy_chunks_duretrieval --out runs/eval/duretrieval.json --split dev

ingest-worker ingest-dataset --dataset lecardv2 --collection policy_chunks_lecardv2 --data-path ./data/datasets/lecardv2
ingest-worker eval-retrieval-only --dataset lecardv2 --collection policy_chunks_lecardv2 --out runs/eval/lecardv2.json
