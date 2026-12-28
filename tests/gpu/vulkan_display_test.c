/* No video driver or swap chain is needed to validate the desktop pipeline. */
#include "display.h"
#include "overlay.h"
#include "test.h"
#include "neu/gpu/vulkan/device.h"

/* Render a blue frame with an opaque green panel at the lower left. */
static void check_frame(struct player_display *display)
{
	enum { W = 64, H = 36, COUNT = NEU_OUTPUT_WIDTH * NEU_OUTPUT_HEIGHT };
	struct neu_err err;
	const u32 *pixels;
	neu_buffer_t rgb;
	CHECK_OK(neu_vk_buffer(&rgb, display->queue, COUNT * 4,
			       VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &err),
		 &err);
	u32 *source = rgb->data;
	for (u32 i = 0; i < COUNT; i++)
		source[i] = 0x00ff4020;
	CHECK_OK(vulkan_composite(display, W, H, rgb, &pixels, &err), &err);
	CHECK(pixels);
	CHECK_EQ(pixels[8 * W + 8], 0xff2040ffU);
	CHECK_EQ(pixels[27 * W + 8], 0xff40ff80U);
	neu_buffer_release(rgb);
}

NEU_TEST(vulkan_desktop_compositor_and_hud)
{
	struct player_display display;
	struct player_view *root, *panel;
	struct overlay *layer;
	cairo_surface_t *image;
	struct neu_err err;
	const u32 *pixels;

	CHECK_OK(player_display_create(&display, NULL, &err), &err);
	layer = display.layer;
	CHECK_OK(player_view_open(&root, NULL, layer, &err), &err);
	player_view_fit(root, layer, (struct player_rect){ 0, 0, 32, 32 });
	panel = player_view_panel(root, (struct player_rect){ 0, 0, 16, 16 },
				  0x40ff80, 1, 0);
	image = cairo_image_surface_create(CAIRO_FORMAT_ARGB32, 32, 32);
	overlay_paint(layer, image);
	pixels = (const u32 *)cairo_image_surface_get_data(image);
	CHECK_EQ(pixels[0], 0U);
	CHECK_EQ(pixels[24 * 32 + 8], 0xff40ff80U);
	CHECK(!layer->dirty);
	check_frame(&display);
	player_view_hide(panel, true);
	CHECK(layer->dirty);
	overlay_paint(layer, image);
	CHECK_EQ(pixels[24 * 32 + 8], 0U);
	cairo_surface_destroy(image);
	player_view_close(root, layer);
	player_display_destroy(&display);
}
