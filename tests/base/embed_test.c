/* A file placed in the executable by neu_embed() reads back byte for byte. */
#include "neu/base/embed.h"
#include "test.h"

NEU_EMBED(neu_embed_embed_fixture_txt);

NEU_TEST(embedded_file_reads_back_exactly)
{
	static const char expected[] = "embedded at build time\nsecond line\n";
	const struct neu_bytes bytes =
		NEU_EMBED_BYTES(neu_embed_embed_fixture_txt);

	CHECK_EQ(bytes.len, strlen(expected));
	CHECK_MEMEQ(bytes.data, expected, bytes.len);
	CHECK_EQ(bytes.data[0], 'e');
	CHECK_EQ(bytes.data[bytes.len - 1], '\n');
}
