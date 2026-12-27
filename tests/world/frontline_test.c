/* examples/frontline.h holds the routes that the diagram tool draws. */
#include "frontline.h"
#include "test.h"

NEU_TEST(paired_openings_have_equal_times)
{
	u32 route;

	for (route = 0; route < NEU_OPENINGS; route++)
		CHECK_EQ(neu_opening_run(0, route), neu_opening_run(1, route));
	CHECK(neu_opening_run(0, 2) < neu_opening_run(0, 0) &&
	      neu_opening_run(0, 2) < neu_opening_run(0, 4));
}
