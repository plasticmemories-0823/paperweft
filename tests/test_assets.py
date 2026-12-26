"""Exercise local staging and mocked transports without fetching anything."""

import hashlib
import io
import os
import socket
import ssl
import tempfile
import traceback
import unittest
from contextlib import redirect_stderr
from http.client import IncompleteRead, RemoteDisconnected
from pathlib import Path
from unittest.mock import call, patch
from urllib.error import HTTPError, URLError
from urllib.request import Request

from study import assets

SOURCE = "https://public.example.invalid/model"
SIGNED = "https://files.example.invalid/download?signature=redaction-test"
DATA = b"the complete asset"
EXPECTED = hashlib.sha256(DATA).hexdigest()


class Response(io.BytesIO):
    def __init__(self, raw=DATA, *, length=None, error=None):
        super().__init__(raw)
        self.headers = {} if length is None else {"Content-Length": str(length)}
        self.error = error

    def read(self, size=-1):
        block = super().read(size)
        if not block and self.error is not None:
            raise self.error
        return block


def response_error(code, retry_after=None):
    headers = {} if retry_after is None else {"Retry-After": retry_after}
    return HTTPError(SIGNED, code, SIGNED, headers, io.BytesIO(b""))


class AssetTransfer(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.target = self.root / "asset"
        self.client = self.enterContext(patch("study.assets.opener")).return_value
        self.wait = self.enterContext(patch("study.assets.time.sleep"))
        self.log = self.enterContext(redirect_stderr(io.StringIO()))

    def fetch(self):
        assets.prepare(self.target, SOURCE, EXPECTED, len(DATA), fetch=True)

    def test_restarts_from_the_public_url_after_tls_eof_and_partial_read(self):
        broken = Response(b"partial", error=TimeoutError(SIGNED))
        self.client.open.side_effect = [
            URLError(ssl.SSLEOFError(8, SIGNED)),
            broken,
            Response(length=len(DATA)),
        ]
        self.fetch()
        self.assertTrue(broken.closed)
        self.assertEqual(self.target.read_bytes(), DATA)
        self.assertEqual(list(self.root.iterdir()), [self.target])
        self.assertEqual(
            self.client.open.call_args_list, [call(SOURCE, timeout=120)] * 3
        )
        self.assertEqual(self.wait.call_args_list, [call(1), call(2)])
        self.assertNotIn("signature", self.log.getvalue())
        self.assertNotIn("https:", self.log.getvalue())
        self.client.open.reset_mock()
        self.fetch()
        self.client.open.assert_not_called()

    def test_transient_errors_are_bounded_and_redacted(self):
        for failure in (
            URLError(TimeoutError(SIGNED)),
            URLError(socket.gaierror(socket.EAI_AGAIN, SIGNED)),
            ConnectionResetError(SIGNED),
            ConnectionAbortedError(SIGNED),
            RemoteDisconnected(SIGNED),
            IncompleteRead(b"partial", 2),
            ssl.SSLEOFError(8, SIGNED),
        ):
            with self.subTest(error=type(failure).__name__):
                self.client.open.reset_mock()
                self.wait.reset_mock()
                self.client.open.side_effect = failure
                try:
                    self.fetch()
                except RuntimeError as error:
                    text = "".join(traceback.format_exception(error))
                    self.assertIn("attempt 3", text)
                    self.assertNotIn("signature", text)
                    self.assertNotIn("files.example", text)
                    self.assertIsNone(error.__context__)
                else:
                    self.fail("Expected retry exhaustion")
                self.assertEqual(self.client.open.call_count, 3)
                self.assertEqual(self.wait.call_count, 2)
                self.assertFalse(list(self.root.iterdir()))
        self.assertNotIn("signature", self.log.getvalue())

    def test_short_content_length_response_gets_a_clean_retry(self):
        self.client.open.side_effect = [
            Response(DATA[:4], length=len(DATA)),
            Response(),
        ]
        self.fetch()
        self.wait.assert_called_once_with(1)
        self.assertEqual(self.target.read_bytes(), DATA)

    def test_http_backoff_respects_small_server_delay(self):
        first, second = response_error(429, "7"), response_error(503)
        self.client.open.side_effect = [first, second, Response()]
        self.fetch()
        self.assertTrue(first.closed and second.closed)
        self.assertEqual(self.wait.call_args_list, [call(7), call(2)])
        self.assertNotIn("signature", self.log.getvalue())
        self.assertEqual(self.target.read_bytes(), DATA)

    def test_permanent_errors_never_retry_or_expose_remote_text(self):
        for failure in (
            URLError(ssl.SSLCertVerificationError(1, SIGNED)),
            ssl.SSLError(1, SIGNED),
            socket.gaierror(socket.EAI_NONAME, SIGNED),
            URLError(SIGNED),
            response_error(403),
            response_error(404),
            response_error(429, "600"),
            response_error(503, "Wed, 09 Jun 2032 10:18:14 GMT"),
            ValueError(SIGNED),
        ):
            with self.subTest(error=type(failure).__name__):
                self.client.open.reset_mock()
                self.client.open.side_effect = [failure, Response()]
                with self.assertRaises(RuntimeError) as exc:
                    self.fetch()
                self.assertIn("attempt 1", str(exc.exception))
                self.assertNotIn("signature", str(exc.exception))
                self.assertIsNone(exc.exception.__context__)
                self.assertEqual(self.client.open.call_count, 1)
                self.wait.assert_not_called()
                self.assertFalse(list(self.root.iterdir()))
        self.assertEqual(self.log.getvalue(), "")

    def test_bad_size_or_digest_leaves_no_artifacts(self):
        for response in (
            Response(DATA + b"!"),
            Response(length=len(DATA) + 1),
            Response(length=-1),
            Response(length=1),
            Response(b"x" * len(DATA)),
        ):
            with self.subTest(headers=response.headers):
                self.client.open.reset_mock()
                self.client.open.side_effect = [response, Response()]
                with self.assertRaises(assets.RejectedAsset):
                    self.fetch()
                self.assertTrue(response.closed)
                self.assertEqual(self.client.open.call_count, 1)
                self.wait.assert_not_called()
                self.assertFalse(list(self.root.iterdir()))

    def test_concurrent_writer_is_preserved(self):
        def from_another_process(url, timeout):
            self.target.write_bytes(b"other file")
            return Response()

        self.client.open.side_effect = from_another_process
        with self.assertRaises(assets.RejectedAsset):
            self.fetch()
        self.assertEqual(list(self.root.iterdir()), [self.target])
        self.assertEqual(self.target.read_bytes(), b"other file")
        self.wait.assert_not_called()

    def test_failed_publication_does_not_create_a_partial_asset(self):
        self.client.open.return_value = Response()
        with (
            patch.object(os, "link", side_effect=PermissionError("file system")),
            self.assertRaises(PermissionError),
        ):
            self.fetch()
        self.assertFalse(list(self.root.iterdir()))
        self.wait.assert_not_called()

    def test_prepopulated_assets_never_call_the_network(self):
        self.target.write_bytes(DATA)
        assets.prepare(self.target, "", EXPECTED, len(DATA))
        self.fetch()
        self.client.open.assert_not_called()
        self.wait.assert_not_called()


class TransportPolicy(unittest.TestCase):
    def test_https_enforced_for_first_request_and_redirects(self):
        handler = assets.HTTPSRedirect()
        request = Request(SOURCE)
        for url in (
            "http://example.invalid/object",
            "file:///unused",
            "https://guest@example.invalid/test",
        ):
            with self.assertRaises(assets.RejectedAsset):
                assets.require_https(url)
            with self.assertRaises(assets.RejectedAsset):
                handler.redirect_request(request, None, 302, "", {}, url)
        redirected = handler.redirect_request(request, None, 302, "", {}, SIGNED)
        self.assertEqual(redirected.full_url, SIGNED)

    def test_uses_local_verified_context_without_installing_a_global_opener(self):
        with (
            patch("study.assets.urllib.request.install_opener") as install,
            patch("study.assets.urllib.request.build_opener") as build,
        ):
            assets.opener()
            install.assert_not_called()
            tls, redirects = build.call_args.args
            self.assertTrue(tls._context.check_hostname)
            self.assertEqual(tls._context.verify_mode, ssl.CERT_REQUIRED)
            self.assertIsInstance(redirects, assets.HTTPSRedirect)
