.syntax unified
.cpu arm7tdmi
.thumb
/* CDFJ+ enters Thumb at $1800. Keep a small veneer here so most of
   $1808..$24ff is available as contiguous space for song-specific code. */
.section .boot,"ax",%progbits
.align 2
.global original_entry
.thumb_func
original_entry:
    ldr r3, entry_pointer
    bx r3
entry_pointer:
    .word cart_entry

.section .text.flash_music,"ax",%progbits
.align 2
.global music_open
.thumb_func
music_open:
    ldr r3, .Lopen
    bx r3
.global music_block
.thumb_func
music_block:
    ldr r3, .Lblock
    bx r3
.global original_open_pointer, original_block_pointer
original_open_pointer:
.Lopen:
    .word 0
original_block_pointer:
.Lblock:
    .word 0
.global original_slice_ticks
original_slice_ticks:
    .word 2040
