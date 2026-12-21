#ifndef SGXL_SHADERS_TRANSLATOR_GLSL_CONST_H
#define SGXL_SHADERS_TRANSLATOR_GLSL_CONST_H

// Token ids and preprocessor directive ids used by the GLSL preprocessor and #if
// expression evaluator.
//
// Ported 1:1 from VitaGL source/utils/preprocessor/const.h (same numeric values; the
// values are used as array indices into the token name table and by the
// "tok.type < PP_DEFINE means punctuation" check). The PP_ prefix avoids collisions
// with platform headers (Windows defines a plain ERROR macro).

#define PP_LESSTHAN2_EQUAL 0
#define PP_GREATERTHAN2_EQUAL 1
#define PP_MINUS_GREATERTHAN_ASTERISK 2
#define PP_AMP2 3
#define PP_PIPE2 4
#define PP_EQUALS2 5
#define PP_EXCLAM_EQUAL 6
#define PP_LESSTHAN_EQUAL 7
#define PP_GREATERTHAN_EQUAL 8
#define PP_LESSTHAN2 9
#define PP_GREATERTHAN2 10
#define PP_PLUS2 11
#define PP_MINUS2 12
#define PP_MINUS_GREATERTHAN 13
#define PP_PLUS_EQUALS 14
#define PP_MINUS_EQUALS 15
#define PP_ASTERISK_EQUALS 16
#define PP_SLASH_EQUALS 17
#define PP_PERCENT_EQUALS 18
#define PP_AMP_EQUALS 19
#define PP_PIPE_EQUALS 20
#define PP_HAT_EQUALS 21
#define PP_DOT_ASTERISK 22
#define PP_LESSTHAN 23
#define PP_GREATERTHAN 24
#define PP_EXCLAM 25
#define PP_EQUALS 26
#define PP_COMMA 27
#define PP_SEMICOLON 28
#define PP_DOT3 29
#define PP_DOT 30
#define PP_OPEN_BRACKET 31
#define PP_CLOSE_BRACKET 32
#define PP_OPEN_BRACE 33
#define PP_CLOSE_BRACE 34
#define PP_OPEN_SQUARE 35
#define PP_CLOSE_SQUARE 36
#define PP_PLUS 37
#define PP_MINUS 38
#define PP_ASTERISK 39
#define PP_SLASH 40
#define PP_PERCENT 41
#define PP_AMP 42
#define PP_PIPE 43
#define PP_HAT 44
#define PP_TILDE 45
#define PP_QUESTION 46
#define PP_COLON2 47
#define PP_COLON 48
#define PP_HASH2 49
#define PP_AT 50
#define PP_BACKSLASH 51

#define PP_DEFINE 52
#define PP_UNDEF 53
#define PP_INCLUDE 54
#define PP_IF 55
#define PP_IFDEF 56
#define PP_IFNDEF 57
#define PP_ELIF 58
#define PP_ELSE 59
#define PP_ENDIF 60
#define PP_LINE 61
#define PP_ERROR 62
#define PP_WARNING 63
#define PP_PRAGMA 64
#define PP_HASH 65

#define PP_NUMBER 66     // eg 123, 123.0, 1.5e-20, 0xFFUL
#define PP_IDENTIFIER 67 // eg main, return, int
#define PP_STRING 68     // "hello, world!\n"
#define PP_CHAR 69       // '\n'
#define PP_WSTRING 70
#define PP_WCHAR 71

#define PP_UNARY_PLUS 72
#define PP_UNARY_MINUS 73
#define PP_UNARY_COMPLEMENT 74
#define PP_UNARY_NOT 75
#define PP_BINARY_PLUS 76
#define PP_BINARY_MINUS 77
#define PP_BINARY_TIMES 78
#define PP_BINARY_DIVIDE 79
#define PP_BINARY_AND 80
#define PP_BINARY_OR 81
#define PP_BINARY_EQUAL 82
#define PP_BINARY_NOT_EQUAL 83
#define PP_BINARY_LESS_THAN_OR_EQUAL 84
#define PP_BINARY_LESS_THAN 85
#define PP_BINARY_GREATER_THAN_OR_EQUAL 86
#define PP_BINARY_GREATER_THAN 87
#define PP_BINARY_BITWISE_AND 88
#define PP_BINARY_BITWISE_OR 89
#define PP_BINARY_BITWISE_XOR 90
#define PP_BINARY_LEFT_SHIFT 91
#define PP_BINARY_RIGHT_SHIFT 92
#define PP_DEFINE_FUNC 93
#define PP_NOEXPAND 94

#define PP_TOKEN_COUNT 95

// Highest punctuation token value (anything above is a "word" token: identifiers,
// numbers, strings, and preprocessor directives, used for whitespace insertion).
#define PP_LAST_PUNCTUATION PP_BACKSLASH

#endif // SGXL_SHADERS_TRANSLATOR_GLSL_CONST_H
