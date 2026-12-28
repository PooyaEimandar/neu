/* What app.c tells the display about the page. */
#ifndef APP_BROWSER_PAGE_H
#define APP_BROWSER_PAGE_H

#include "neu/base/kernel.h"

/* The canvas that the frames are drawn on, and what gets the mouse. */
#define PAGE_CANVAS "#frame"
#define PAGE_STAGE "#stage"

/* Entry points called by the page's virtual controller. */
void page_pad_key(int code, int down);
void page_pad_aim(double dx, double dy);

/*
 * Call @call at every refresh of the screen, before the frame loop goes on,
 * with the time of the refresh on the clock of player_now(). NULL ends that.
 */
void page_on_refresh(void (*call)(void *ctx, double time), void *ctx);

#endif /* APP_BROWSER_PAGE_H */
