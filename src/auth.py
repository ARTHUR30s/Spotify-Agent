import base64
import json
import os
import secrets
import time
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import requests
from dotenv import load_dotenv

from src.logger import get_logger, setup_logging

load_dotenv()

logger = get_logger(__name__)

AUTH_URL = "https://accounts.spotify.com/authorize"
TOKEN_URL = "https://accounts.spotify.com/api/token"
SCOPES = " ".join([
    "user-read-currently-playing",
    "user-read-recently-played",
    "user-library-read",
    "playlist-read-private",
    "playlist-modify-private",
    "playlist-modify-public",
    "ugc-image-upload",
])


class SpotifyAuth:
    def __init__(self, token_path: str | None = None):
        self.client_id = os.environ["SPOTIFY_CLIENT_ID"]
        self.client_secret = os.environ["SPOTIFY_CLIENT_SECRET"]
        self.redirect_uri = os.environ["SPOTIFY_REDIRECT_URI"]
        self.token_path = Path(token_path or os.getenv("TOKEN_PATH", "tokens.json"))

    def _basic_auth_header(self) -> dict:
        creds = f"{self.client_id}:{self.client_secret}".encode()
        encoded = base64.b64encode(creds).decode()
        return {
            "Authorization": f"Basic {encoded}",
            "Content-Type": "application/x-www-form-urlencoded",
        }

    def _save_tokens(self, data: dict, existing_refresh: str | None = None) -> dict:
        tokens = {
            "access_token": data["access_token"],
            # Spotify does not always return a new refresh_token on refresh
            "refresh_token": data.get("refresh_token") or existing_refresh,
            "expires_at": int(time.time()) + data["expires_in"],
        }
        self.token_path.write_text(json.dumps(tokens, indent=2))
        return tokens

    def _load_tokens(self) -> dict | None:
        if not self.token_path.exists():
            return None
        return json.loads(self.token_path.read_text())

    def authorize_interactive(self) -> dict:
        """One-time browser login to obtain initial access + refresh tokens."""
        state = secrets.token_urlsafe(16)
        params = urllib.parse.urlencode({
            "client_id": self.client_id,
            "response_type": "code",
            "redirect_uri": self.redirect_uri,
            "scope": SCOPES,
            "state": state,
        })
        login_url = f"{AUTH_URL}?{params}"

        parsed_redirect = urllib.parse.urlparse(self.redirect_uri)
        auth_result = {}

        class CallbackHandler(BaseHTTPRequestHandler):
            def do_GET(self):
                query = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
                auth_result["code"] = query.get("code", [None])[0]
                auth_result["state"] = query.get("state", [None])[0]
                auth_result["error"] = query.get("error", [None])[0]

                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.end_headers()
                self.wfile.write(b"<h2>Authorized! You can close this tab.</h2>")

            def log_message(self, format, *args):
                pass  # Silence default HTTP server logs

        server = HTTPServer((parsed_redirect.hostname, parsed_redirect.port), CallbackHandler)
        logger.info("Waiting for Spotify OAuth callback on %s:%s...", parsed_redirect.hostname, parsed_redirect.port)
        # Keep the clickable OAuth prompt readable in the console without writing OAuth params to agent.log.
        print(f"\nOpen this URL in your browser to authorize:\n{login_url}\n", flush=True)
        webbrowser.open(login_url)

        server.handle_request()  # Wait for the single callback request
        server.server_close()

        if auth_result.get("error"):
            raise RuntimeError(f"Spotify authorization failed: {auth_result['error']}")
        if auth_result.get("state") != state:
            raise RuntimeError("OAuth state mismatch. Aborting.")

        resp = requests.post(
            TOKEN_URL,
            headers=self._basic_auth_header(),
            data={
                "grant_type": "authorization_code",
                "code": auth_result["code"],
                "redirect_uri": self.redirect_uri,
            },
            timeout=15,
        )
        resp.raise_for_status()
        logger.info("Spotify authorization succeeded; tokens saved to %s.", self.token_path)
        return self._save_tokens(resp.json())

    def _refresh_tokens(self, refresh_token: str) -> dict:
        resp = requests.post(
            TOKEN_URL,
            headers=self._basic_auth_header(),
            data={
                "grant_type": "refresh_token",
                "refresh_token": refresh_token,
            },
            timeout=15,
        )
        resp.raise_for_status()
        return self._save_tokens(resp.json(), existing_refresh=refresh_token)

    def get_access_token(self) -> str:
        """Returns a valid access token, refreshing or prompting login as needed."""
        tokens = self._load_tokens()
        if tokens is None:
            tokens = self.authorize_interactive()
        elif time.time() >= tokens["expires_at"] - 60:
            tokens = self._refresh_tokens(tokens["refresh_token"])
        return tokens["access_token"]


if __name__ == "__main__":
    setup_logging()
    auth = SpotifyAuth()
    token = auth.get_access_token()

    me = requests.get(
        "https://api.spotify.com/v1/me",
        headers={"Authorization": f"Bearer {token}"},
        timeout=15,
    )
    me.raise_for_status()
    profile = me.json()
    logger.info("Connected as: %s (id: %s)", profile["display_name"], profile["id"])