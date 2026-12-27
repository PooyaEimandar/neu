/* What SDL leaves out of the window, asked of AppKit. */
#import <AppKit/AppKit.h>
#import <QuartzCore/QuartzCore.h>

#include "app.h"

#include <SDL3/SDL_properties.h>
#include <SDL3/SDL_video.h>

/* The interval of the timer that calls back while AppKit runs a loop. */
#define MEANWHILE 0.004

/*
 * AppKit drags a window by its title bar in a mode of its own. It has no name
 * in the headers, and is none of the common modes.
 */
#define MOVING_MODE @"_NSMoveTimerRunLoopMode"

void player_activity_begin(struct player_activity *activity)
{
	NSActivityOptions options =
		NSActivityUserInitiatedAllowingIdleSystemSleep |
		NSActivityLatencyCritical;

	if (activity->token)
		return;
	@autoreleasepool {
		activity->token = [[[NSProcessInfo processInfo]
			beginActivityWithOptions:options
					  reason:@"Presenting interactive Frontline "
						 @"gameplay at 60 Hz"] retain];
	}
}

void player_activity_end(struct player_activity *activity)
{
	if (!activity->token)
		return;
	@autoreleasepool {
		[[NSProcessInfo processInfo] endActivity:activity->token];
	}
	[(id)activity->token release];
	activity->token = NULL;
}

void *player_appkit_window(struct SDL_Window *window)
{
	return SDL_GetPointerProperty(SDL_GetWindowProperties(window),
				      SDL_PROP_WINDOW_COCOA_WINDOW_POINTER,
				      NULL);
}

double player_appkit_event_time(void)
{
	double time;

	@autoreleasepool {
		time = [NSApp currentEvent].timestamp;
	}
	return time > 0.0 ? time : player_now();
}

bool player_appkit_key_repeats(void)
{
	NSEvent *event;

	@autoreleasepool {
		event = [NSApp currentEvent];
		/* Any other event raises an exception when asked. */
		return event.type == NSEventTypeKeyDown && event.isARepeat;
	}
}

bool player_appkit_is_visible(struct SDL_Window *window)
{
	@autoreleasepool {
		NSWindow *ns = player_appkit_window(window);

		return ns.occlusionState & NSWindowOcclusionStateVisible;
	}
}

void player_appkit_set_accessory(void)
{
	@autoreleasepool {
		[[NSApplication sharedApplication]
			setActivationPolicy:
				NSApplicationActivationPolicyAccessory];
	}
}

void player_appkit_start_timer(struct player_app *app)
{
	NSRunLoop *loop;
	NSTimer *timer;

	if (app->timer)
		return;
	@autoreleasepool {
		timer = [NSTimer
			timerWithTimeInterval:MEANWHILE
				      repeats:YES
					block:^(NSTimer *unused) {
						(void)unused;
						if (app->meanwhile)
							app->meanwhile(
								app->ctx);
					}];
		loop = [NSRunLoop currentRunLoop];
		[loop addTimer:timer forMode:NSEventTrackingRunLoopMode];
		[loop addTimer:timer forMode:NSModalPanelRunLoopMode];
		[loop addTimer:timer forMode:MOVING_MODE];
		app->timer = [timer retain];
	}
}

void player_appkit_stop_timer(struct player_app *app)
{
	NSTimer *timer = app->timer;

	if (!timer)
		return;
	app->timer = NULL;
	@autoreleasepool {
		[timer invalidate];
		[timer release];
	}
}

void player_appkit_update_windows(void)
{
	@autoreleasepool {
		[[NSApplication sharedApplication] updateWindows];
	}
}

void player_appkit_flush(void)
{
	@autoreleasepool {
		[CATransaction flush];
	}
}

void player_appkit_with_pool(void (*body)(void *ctx), void *ctx)
{
	@autoreleasepool {
		body(ctx);
	}
}
