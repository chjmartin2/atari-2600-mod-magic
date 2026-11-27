.syntax unified
.cpu arm7tdmi
.thumb
.section .text.switch,"ax",%progbits
.align 2
.global switch_task
.thumb_func
switch_task:
    push {r4-r7,lr}
    mov r4,r8
    mov r5,r9
    mov r6,r10
    mov r7,r11
    push {r4-r7}
    mov r2,sp
    str r2,[r0]
    ldr r2,[r1]
    mov sp,r2
    pop {r4-r7}
    mov r8,r4
    mov r9,r5
    mov r10,r6
    mov r11,r7
    pop {r4-r7}
    pop {r3}
    bx r3

