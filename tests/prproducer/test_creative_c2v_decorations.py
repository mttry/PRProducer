import unittest

from prproducer.creative_c2v import requested_decorations


class RequestedDecorationsTest(unittest.TestCase):
    def test_atmosphere_request_is_recognised(self):
        wanted = requested_decorations(
            'Show a garden with petals drifting down, then the couple; finally the logo.', 2)
        self.assertEqual(wanted['content'], {0: ['petals'], 1: ['petals']})

        wanted = requested_decorations('A bonfire with embers floating up, then the night sky.', 2)
        self.assertEqual(wanted['content'], {0: ['stardust'], 1: ['stardust']})

    def test_brand_name_is_not_an_atmosphere_request(self):
        """A coffee brand called EMBER does not ask for drifting embers."""
        query = ('Create a warm, refined coffee brand short for EMBER: first show a cafe interior '
                 'with the title "Make time for a good cup"; then show pour-over coffee brewing '
                 'with the title "Pour and steam"; finally present a flame logo and "EMBER COFFEE". '
                 'The film is about 10 seconds long.')
        self.assertEqual(requested_decorations(query, 2), {'content': {}, 'finale': []})

    def test_quoted_title_is_not_an_atmosphere_request(self):
        self.assertEqual(requested_decorations('Show a film titled "Snowfall" about hiking.', 2),
                         {'content': {}, 'finale': []})
        self.assertEqual(requested_decorations('片名《飘雪》的徒步短片。', 2),
                         {'content': {}, 'finale': []})

    def test_a_named_brand_does_not_suppress_a_real_request(self):
        """Masking a name must not hide an actual decoration elsewhere in the query."""
        wanted = requested_decorations(
            'A short for EMBER: show a street with snowflakes falling, then the storefront.', 2)
        self.assertEqual(wanted['content'], {0: ['snow'], 1: ['snow']})

    def test_clause_scoped_request_stays_on_its_own_scene(self):
        wanted = requested_decorations('先是花瓣飘落的庭院，然后是安静的客厅。', 2)
        self.assertEqual(wanted['content'], {0: ['petals']})


if __name__ == '__main__':
    unittest.main()
