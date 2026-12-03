# Non-secret settings for this deployment. Safe to commit.
owner     = "waleed"
image_tag = "d6412855388c2d6b9996bf98d5f13552922742fe"

# 8000 is already used by the Lab 3 docker compose container.
host_port = 8080

# Change this through a pull request to practise Task 5.
memory_mb = 2048

# Task 5: small change through a PR. Raise the confidence needed before the
# API answers HOLDING/EMPTY on its own (below it, a person reviews).
review_threshold = "0.75"
