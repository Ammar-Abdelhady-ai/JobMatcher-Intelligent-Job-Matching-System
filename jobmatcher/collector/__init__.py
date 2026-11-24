"""The data-collection service: keeps the jobs database up to date.

  service.py   the always-on loop (all sites in parallel, only new/changed jobs)
  scrapers/    one module per job site + shared fetching/parsing helpers
  merge.py     clean and merge CSV files (used to import the 2023 dataset)

Run with:  python -m jobmatcher collect
"""
