.syntax unified
.cpu arm7tdmi
.thumb
.section .text.abi,"ax",%progbits
.global __aeabi_uidiv
.global __aeabi_uidivmod
.thumb_func
__aeabi_uidiv:
.thumb_func
__aeabi_uidivmod:
    cmp r1,#0
    beq 4f
    push {r4,lr}
    movs r2,#0
    movs r3,#0
    movs r4,#32
1:  lsls r0,r0,#1
    adcs r3,r3
    lsls r2,r2,#1
    cmp r3,r1
    bcc 2f
    subs r3,r3,r1
    adds r2,#1
2:  subs r4,#1
    bne 1b
    movs r0,r2
    movs r1,r3
    pop {r4}
    pop {r3}
    bx r3
4:  movs r1,r0
    movs r0,#0
    bx lr
.global __aeabi_memclr4
.thumb_func
__aeabi_memclr4:
    movs r2,#0
5:  cmp r1,#4
    bcc 6f
    stmia r0!,{r2}
    subs r1,#4
    b 5b
6:  cmp r1,#0
    beq 8f
7:  strb r2,[r0]
    adds r0,#1
    subs r1,#1
    bne 7b
8:  bx lr

