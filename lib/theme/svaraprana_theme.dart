import 'package:flutter/material.dart';

/// Calm, trustworthy healthcare design system with warm neutrals and restrained sage green.
class SvaraPranaTheme {
  static const Color canvas = Color(0xFFF7F5F0);
  static const Color surface = Color(0xFFFFFFFF);
  static const Color surfaceSubtle = Color(0xFFEDEAE2);
  static const Color border = Color(0xFFE0DBD0);

  static const Color inkPrimary = Color(0xFF1D2621);
  static const Color inkSecondary = Color(0xFF55615B);
  static const Color inkMuted = Color(0xFF738079);

  static const Color sage = Color(0xFF3D6B59);
  static const Color sageDark = Color(0xFF2B4D40);
  static const Color sageSoft = Color(0xFFE8F0EC);

  static const Color caution = Color(0xFFB45309);
  static const Color cautionSoft = Color(0xFFFEF3C7);

  static const Color emergency = Color(0xFFB91C1C);
  static const Color emergencySoft = Color(0xFFFEE2E2);

  static ThemeData buildTheme() {
    const colorScheme = ColorScheme.light(
      primary: sage,
      onPrimary: Colors.white,
      primaryContainer: sageSoft,
      onPrimaryContainer: sageDark,
      secondary: Color(0xFF4F6F62),
      onSecondary: Colors.white,
      surface: surface,
      onSurface: inkPrimary,
      error: emergency,
      onError: Colors.white,
    );

    return ThemeData(
      useMaterial3: true,
      colorScheme: colorScheme,
      scaffoldBackgroundColor: canvas,
      cardTheme: CardThemeData(
        color: surface,
        elevation: 0,
        margin: EdgeInsets.zero,
        shape: RoundedRectangleBorder(
          borderRadius: BorderRadius.circular(14),
          side: const BorderSide(color: border, width: 1),
        ),
      ),
      appBarTheme: const AppBarTheme(
        backgroundColor: surface,
        foregroundColor: inkPrimary,
        elevation: 0,
        scrolledUnderElevation: 0,
        surfaceTintColor: Colors.transparent,
      ),
      inputDecorationTheme: InputDecorationTheme(
        filled: true,
        fillColor: surface,
        border: OutlineInputBorder(
          borderRadius: BorderRadius.circular(10),
          borderSide: const BorderSide(color: border),
        ),
        enabledBorder: OutlineInputBorder(
          borderRadius: BorderRadius.circular(10),
          borderSide: const BorderSide(color: border),
        ),
        focusedBorder: OutlineInputBorder(
          borderRadius: BorderRadius.circular(10),
          borderSide: const BorderSide(color: sage, width: 1.6),
        ),
      ),
      textTheme: const TextTheme(
        headlineSmall: TextStyle(fontSize: 22, fontWeight: FontWeight.w700, color: inkPrimary, letterSpacing: -0.3),
        titleMedium: TextStyle(fontSize: 16, fontWeight: FontWeight.w600, color: inkPrimary),
        bodyMedium: TextStyle(fontSize: 14.5, height: 1.45, color: inkPrimary),
        bodySmall: TextStyle(fontSize: 13, height: 1.4, color: inkSecondary),
      ),
    );
  }
}
