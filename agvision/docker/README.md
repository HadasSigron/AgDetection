# How to run Docker + build the DB (first time)
cd docker
docker compose up -d                 # starts Postgres and applies init_db/000_baseline.sql on a fresh volume
docker compose run --rm migrator     # applies ../migrations/*.sql (if any)

# Daily workflow (after pulling new migrations)
cd docker
docker compose up -d                 # ensure DB is up
docker compose run --rm migrator     # apply new migrations only

# Verify (optional)
docker compose exec db psql -U aguser -d agdetection -c "\dt+"
docker compose exec db psql -U aguser -d agdetection -c "\dx"
# exit pager: q     exit psql: \q