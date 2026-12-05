SELECT 'CREATE ROLE tennis_web_reader LOGIN PASSWORD ''tennis_web_reader'''
WHERE NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'tennis_web_reader')
\gexec
ALTER ROLE tennis_web_reader IN DATABASE tennis_web_dev SET default_transaction_read_only = on;

REVOKE CONNECT, TEMPORARY ON DATABASE tennis_web_dev FROM PUBLIC;
GRANT CONNECT ON DATABASE tennis_web_dev TO tennis_web_reader;
GRANT USAGE ON SCHEMA public TO tennis_web_reader;
GRANT SELECT ON ALL TABLES IN SCHEMA public TO tennis_web_reader;
ALTER DEFAULT PRIVILEGES FOR ROLE tennis_web_builder IN SCHEMA public
    GRANT SELECT ON TABLES TO tennis_web_reader;
