-- Apply after upgrading the Web schema. Set the requester password with psql \password.
SELECT 'CREATE ROLE tennis_web_requester LOGIN'
WHERE NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'tennis_web_requester')
\gexec

GRANT CONNECT ON DATABASE tennis_web_dev TO tennis_web_requester;
GRANT USAGE ON SCHEMA tennis_web TO tennis_web_reader, tennis_web_requester;
GRANT SELECT ON tennis_web.accounts, tennis_web.account_players, tennis_web.match_grants,
    tennis_web.media_consents, tennis_web.sessions, tennis_web.player_profiles TO tennis_web_reader;
GRANT SELECT (id, google_sub, status, role), INSERT (google_sub, email, display_name)
    ON tennis_web.accounts TO tennis_web_requester;
GRANT INSERT (account_id) ON tennis_web.access_requests TO tennis_web_requester;
GRANT SELECT (id, google_sub, expires_at), INSERT (google_sub, expires_at)
    ON tennis_web.sessions TO tennis_web_requester;
GRANT DELETE ON tennis_web.sessions TO tennis_web_requester;
