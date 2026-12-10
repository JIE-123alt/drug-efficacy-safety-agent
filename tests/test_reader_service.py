"""Reader service checks against the real walkthrough publication and a simulated Europe PMC outage."""

import json
import threading
import unittest
from http.server import ThreadingHTTPServer
from unittest import mock
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from outcomecheck import demo
from outcomecheck.import_trial import SourceUnavailable
from outcomecheck.publications import WALKTHROUGH, abstract, publication


OUTAGE = SourceUnavailable("Europe PMC is unavailable. Check the connection and retry.")


class ReaderServiceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), demo.Reader)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.base = f"http://127.0.0.1:{cls.server.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def request(self, path, body=None):
        data = None if body is None else json.dumps(body).encode("utf-8")
        request = Request(self.base + path, data=data, headers={"Content-Type": "application/json"})
        try:
            with urlopen(request, timeout=120) as response:
                return response.status, json.load(response)
        except HTTPError as error:
            return error.code, json.load(error)

    def test_catalogue_abstract_reads_the_pinned_publication_not_europe_pmc(self):
        # Europe PMC indexes this randomized trial only as a journal article, so its
        # import gate rejects it; the catalogue copy is already a selected RCT.
        with mock.patch.object(demo, "load_trial", side_effect=AssertionError("Europe PMC was queried")):
            status, body = self.request(f"/api/abstract?pmcid={WALKTHROUGH}")
        self.assertEqual(status, 200, body)
        self.assertEqual(body["text"], abstract(publication(WALKTHROUGH)))
        self.assertIn("combined duloxetine (−2.47 ± 0.18)", body["text"])

    def test_europe_pmc_outage_reaches_the_reader_as_503_with_its_message(self):
        with mock.patch.object(demo, "load_trial", side_effect=OUTAGE):
            for path, body in [("/api/trial?pmcid=PMC4682474", None),
                               ("/api/abstract?pmcid=PMC4682474", None),
                               ("/api/custom-brief", {"pmcid": "PMC4682474", "intervention": "Duloxetine",
                                                      "comparator": "Placebo", "outcomes": ["Pain", "Nausea"]})]:
                with self.subTest(path=path):
                    status, reply = self.request(path, body)
                    self.assertEqual(status, 503, reply)
                    self.assertEqual(reply["error"], str(OUTAGE))


if __name__ == "__main__":
    unittest.main()
