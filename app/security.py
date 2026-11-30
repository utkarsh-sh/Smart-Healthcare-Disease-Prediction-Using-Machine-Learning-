"""Basic browser security for the academic prototype."""

from flask import request


def install_security_headers(app):

    @app.after_request
    def protect_response(response):

        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"

        response.headers["Permissions-Policy"] = (
            "camera=(), microphone=(), geolocation=()"
        )

        if request.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store, private"

        elif response.mimetype == "text/html":
            response.headers["Cache-Control"] = "no-store, private"

        return response

    return app
