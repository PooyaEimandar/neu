/*
 * The overlay in AppKit's views, and what hud.h asks of the window for measured
 * runs.
 */
#import <AppKit/AppKit.h>
#import <QuartzCore/QuartzCore.h>

#include "view.h"

#include <SDL3/SDL_video.h>

#include "hud.h"
#include "neu/gpu/gpu.h"

/*
 * Everything the HUD draws is below this view. No part of it takes a mouse
 * event, so SDL's own view underneath gets them all.
 */
@interface PlayerOverlay : NSView
@end

@implementation PlayerOverlay

- (NSView *)hitTest:(NSPoint)point
{
	(void)point;
	return nil;
}

@end

static NSView *native(struct player_view *view)
{
	return (NSView *)view;
}

static struct player_view *opaque(NSView *view)
{
	return (struct player_view *)view;
}

static NSColor *color(u32 rgb, double alpha)
{
	return [NSColor colorWithSRGBRed:(double)(rgb >> 16 & 255) / 255.0
				   green:(double)(rgb >> 8 & 255) / 255.0
				    blue:(double)(rgb & 255) / 255.0
				   alpha:alpha];
}

static NSRect rect(struct player_rect r)
{
	return NSMakeRect(r.x, r.y, r.width, r.height);
}

static NSString *string(const char *text)
{
	return [NSString stringWithUTF8String:text] ?: @"";
}

/* Add a filled rectangle of this class to @parent, which then owns it. */
static NSView *panel_of(Class type, NSView *parent, NSRect frame, NSColor *fill,
			double radius)
{
	NSView *view = [[[type alloc] initWithFrame:frame] autorelease];
	CALayer *layer;

	view.wantsLayer = YES;
	layer = view.layer;
	layer.cornerRadius = radius;
	layer.backgroundColor = fill.CGColor;
	[parent addSubview:view];
	return view;
}

/* What the window looks like behind the HUD. */
static void dress(NSWindow *window)
{
	NSAppearance *dark =
		[NSAppearance appearanceNamed:NSAppearanceNameDarkAqua];

	window.backgroundColor = [NSColor blackColor];
	if (dark)
		window.appearance = dark;
	/*
	 * SDL gives its windows the sRGB colour space. Go back to the screen's,
	 * which a plain window has: the pixels of the HUD depend on it.
	 */
	window.colorSpace = nil;
	window.contentView.wantsLayer = YES;
}

int player_view_open(struct player_view **out, struct SDL_Window *window,
		     player_layer_t layer, struct neu_err *err)
{
	NSWindow *ns = player_appkit_window(window);
	NSView *view;

	BUG_ON(![NSThread isMainThread]);
	if (!ns)
		return neu_fail(err, -EOPNOTSUPP,
				"The HUD needs a window of AppKit");
	@autoreleasepool {
		dress(ns);
		view = panel_of([PlayerOverlay class], ns.contentView,
				ns.contentView.bounds, color(0, 1.0), 0.0);
		[layer retain];
		[view.layer addSublayer:layer];
		[ns center];
	}
	*out = opaque(view);
	return 0;
}

void player_view_close(struct player_view *view, player_layer_t layer)
{
	@autoreleasepool {
		[layer removeFromSuperlayer];
		[native(view) removeFromSuperview];
		[layer release];
	}
}

void player_view_fit(struct player_view *view, player_layer_t layer,
		     struct player_rect frame)
{
	@autoreleasepool {
		[CATransaction begin];
		[CATransaction setDisableActions:YES];
		native(view).frame = rect(frame);
		layer.frame = NSMakeRect(0.0, 0.0, frame.width, frame.height);
		[CATransaction commit];
	}
}

void player_view_fit_group(struct player_view *view, double width,
			   double height, double scale)
{
	NSView *group = native(view);

	group.frame = NSMakeRect(0, 0, width, height);
	group.bounds = NSMakeRect(0, 0, width / scale, height / scale);
}

void player_view_direct(struct player_view *view, struct SDL_Window *window,
			player_layer_t layer)
{
	NSWindow *ns = player_appkit_window(window);

	@autoreleasepool {
		NSView *root = ns.contentView;

		[CATransaction begin];
		[CATransaction setDisableActions:YES];
		[layer removeFromSuperlayer];
		layer.opaque = YES;
		layer.contentsGravity = kCAGravityResizeAspect;
		layer.backgroundColor = color(0, 1.0).CGColor;
		layer.frame = root.bounds;
		layer.autoresizingMask = kCALayerWidthSizable |
					 kCALayerHeightSizable;
		[root.layer addSublayer:layer];
		native(view).hidden = YES;
		[CATransaction commit];
	}
}

struct player_view *player_view_panel(struct player_view *parent,
				      struct player_rect frame, u32 rgb,
				      double alpha, double radius)
{
	NSView *view;

	@autoreleasepool {
		view = panel_of([NSView class], native(parent), rect(frame),
				color(rgb, alpha), radius);
	}
	return opaque(view);
}

struct player_view *player_view_text(struct player_view *parent,
				     struct player_rect frame,
				     const char *value, double size,
				     double weight, u32 rgb)
{
	NSTextField *field;

	@autoreleasepool {
		field = [NSTextField labelWithString:string(value)];
		field.font = [NSFont monospacedDigitSystemFontOfSize:size
							      weight:weight];
		field.textColor = color(rgb, 1.0);
		field.frame = rect(frame);
		[native(parent) addSubview:field];
	}
	return opaque(field);
}

void player_view_center_line(struct player_view *view, bool horizontal)
{
	@autoreleasepool {
		NSTextField *field = (NSTextField *)view;
		NSRect frame = field.frame;
		CGFloat height = field.intrinsicContentSize.height;

		if (horizontal)
			field.alignment = NSTextAlignmentCenter;
		frame.origin.y = NSMidY(frame) - height * 0.5;
		frame.size.height = height;
		field.frame = frame;
	}
}

void player_view_write(struct player_view *view, const char *value)
{
	@autoreleasepool {
		((NSTextField *)view).stringValue = string(value);
	}
}

void player_view_ink(struct player_view *view, u32 rgb, double alpha)
{
	@autoreleasepool {
		((NSTextField *)view).textColor = color(rgb, alpha);
	}
}

void player_view_fill(struct player_view *view, u32 rgb, double alpha)
{
	@autoreleasepool {
		native(view).layer.backgroundColor = color(rgb, alpha).CGColor;
	}
}

void player_view_fade(struct player_view *view, double alpha)
{
	native(view).alphaValue = alpha;
}

void player_view_hide(struct player_view *view, bool hidden)
{
	native(view).hidden = hidden;
}

void player_view_move(struct player_view *view, double x, double y)
{
	[native(view) setFrameOrigin:NSMakePoint(x, y)];
}

void player_view_place(struct player_view *view, struct player_rect frame)
{
	native(view).frame = rect(frame);
}

void player_view_turn(struct player_view *view, double degrees)
{
	native(view).frameRotation = degrees;
}

/* The window of a measured run */

void player_hud_benchmark_preview(struct player_hud *hud)
{
	enum { WIDTH = 416, HEIGHT = 234 };
	NSWindow *w = player_appkit_window(hud->window);
	NSScreen *screen;
	NSPoint corner;
	NSRect area;

	@autoreleasepool {
		SDL_SetWindowTitle(
			hud->window,
			"Frontline - Performance test - " NEU_GPU_NAME);
		SDL_SetWindowMinimumSize(hud->window, WIDTH, HEIGHT);
		SDL_SetWindowSize(hud->window, WIDTH, HEIGHT);
		screen = [NSScreen mainScreen];
		if (screen) {
			/* The bottom right of the screen, 12 points in. */
			area = screen.visibleFrame;
			corner.x =
				area.origin.x + area.size.width - WIDTH - 12.0;
			corner.y = area.origin.y + w.frame.size.height + 12.0;
			[w setFrameTopLeftPoint:corner];
		}
	}
	player_hud_float_benchmark(hud);
}

void player_hud_float_benchmark(struct player_hud *hud)
{
	NSWindow *w = player_appkit_window(hud->window);

	@autoreleasepool {
		w.canHide = NO;
		w.hidesOnDeactivate = NO;
		w.animationBehavior = NSWindowAnimationBehaviorNone;
		SDL_SetWindowAlwaysOnTop(hud->window, true);
		/*
		 * Keep a floating measurement window in view across Spaces and
		 * Stage Manager sets. Never change the level of the window of
		 * an interactive game.
		 */
		w.collectionBehavior =
			NSWindowCollectionBehaviorCanJoinAllSpaces |
			NSWindowCollectionBehaviorFullScreenAuxiliary |
			NSWindowCollectionBehaviorStationary |
			NSWindowCollectionBehaviorCanJoinAllApplications;
		/* SDL must know that it is shown. */
		SDL_ShowWindow(hud->window);
		[w orderFrontRegardless];
	}
}

void player_hud_order_front_regardless(struct player_hud *hud)
{
	NSWindow *w = player_appkit_window(hud->window);

	@autoreleasepool {
		[w orderFrontRegardless];
	}
}

void player_hud_move_to_corner(struct player_hud *hud, bool top_left)
{
	NSWindow *w = player_appkit_window(hud->window);
	NSScreen *screen;
	NSPoint corner;
	NSRect area;

	@autoreleasepool {
		screen = w.screen;
		if (!screen)
			return;
		area = screen.visibleFrame;
		corner = area.origin;
		if (top_left)
			corner.y = area.origin.y + area.size.height -
				   w.frame.size.height;
		else
			corner.x = area.origin.x + area.size.width -
				   w.frame.size.width;
		[w setFrameOrigin:corner];
	}
}
