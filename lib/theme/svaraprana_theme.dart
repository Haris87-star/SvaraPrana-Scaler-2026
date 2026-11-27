import 'package:flutter/material.dart';

/// Quiet Luxury Healthcare Design System — SvaraPrana Phase 5 ("Care that listens.")
class SvaraPranaTheme {
  // Exact Phase 5 Color Tokens
  static const Color deepForest = Color(0xFF173C34);
  static const Color deepForestDark = Color(0xFF102B25);
  static const Color warmIvory = Color(0xFFF7F4ED);
  static const Color warmIvoryTint = Color(0xFFEFEBE0);
  static const Color champagneGold = Color(0xFFB99A60);
  static const Color softSage = Color(0xFFDCE5D8);
  static const Color cardPorcelain = Color(0xFFFFFCF7);
  static const Color charcoalInk = Color(0xFF222824);
  static const Color mutedTerracotta = Color(0xFFAD5145);
  static const Color terracottaSoft = Color(0xFFF9EAE7);
  static const Color terracottaInk = Color(0xFF84362C);

  // Backwards-compatible semantic aliases
  static const Color canvas = warmIvory;
  static const Color surface = cardPorcelain;
  static const Color border = borderHairline;
  static const Color inkPrimary = charcoalInk;
  static const Color inkSecondary = Color(0xFF4E5A53);
  static const Color inkMuted = Color(0xFF5A6760);
  static const Color sage = deepForest;
  static const Color sageDark = deepForestDark;
  static const Color sageSoft = softSage;
  static const Color borderHairline = Color(0x1F173C34);
  static const Color borderStrong = Color(0x3D173C34);
  static const Color caution = Color(0xFF8F6018);
  static const Color cautionSoft = Color(0xFFF6ECD9);
  static const Color emergency = mutedTerracotta;
  static const Color emergencySoft = terracottaSoft;

  static ThemeData buildTheme() {
    final colorScheme = ColorScheme.fromSeed(
      seedColor: deepForest,
      surface: cardPorcelain,
      primary: deepForest,
      secondary: champagneGold,
      error: mutedTerracotta,
      brightness: Brightness.light,
    );

    return ThemeData(
      useMaterial3: true,
      colorScheme: colorScheme,
      fontFamily: 'Manrope',
      scaffoldBackgroundColor: warmIvory,
      appBarTheme: const AppBarTheme(
        backgroundColor: deepForest,
        foregroundColor: cardPorcelain,
        elevation: 0,
        centerTitle: false,
        titleTextStyle: TextStyle(
          fontFamily: 'CormorantGaramond',
          fontSize: 24,
          fontWeight: FontWeight.w600,
          color: cardPorcelain,
          letterSpacing: 0.2,
        ),
      ),
      cardTheme: CardThemeData(
        color: cardPorcelain,
        elevation: 0,
        margin: EdgeInsets.zero,
        shape: RoundedRectangleBorder(
          borderRadius: BorderRadius.circular(18),
          side: const BorderSide(color: Color(0x22173C34), width: 1),
        ),
      ),
      navigationBarTheme: NavigationBarThemeData(
        backgroundColor: cardPorcelain,
        indicatorColor: softSage,
        surfaceTintColor: Colors.transparent,
        labelTextStyle: WidgetStateProperty.resolveWith((states) {
          final selected = states.contains(WidgetState.selected);
          return TextStyle(
            fontFamily: 'Manrope',
            fontSize: 12,
            fontWeight: selected ? FontWeight.w700 : FontWeight.w500,
            color: selected ? deepForest : inkSecondary,
          );
        }),
      ),
      navigationRailTheme: const NavigationRailThemeData(
        backgroundColor: deepForest,
        indicatorColor: cardPorcelain,
        selectedIconTheme: IconThemeData(color: deepForest),
        unselectedIconTheme: IconThemeData(color: softSage),
        selectedLabelTextStyle: TextStyle(
          fontFamily: 'Manrope',
          fontWeight: FontWeight.w700,
          color: cardPorcelain,
        ),
        unselectedLabelTextStyle: TextStyle(
          fontFamily: 'Manrope',
          fontWeight: FontWeight.w500,
          color: softSage,
        ),
      ),
      textTheme: const TextTheme(
        headlineMedium: TextStyle(
          fontFamily: 'PlayfairDisplay',
          fontSize: 28,
          fontWeight: FontWeight.w600,
          color: deepForest,
          height: 1.2,
        ),
        headlineSmall: TextStyle(
          fontFamily: 'PlayfairDisplay',
          fontSize: 22,
          fontWeight: FontWeight.w600,
          color: deepForest,
          height: 1.25,
        ),
        titleLarge: TextStyle(
          fontFamily: 'PlayfairDisplay',
          fontSize: 19,
          fontWeight: FontWeight.w600,
          color: deepForest,
        ),
        titleMedium: TextStyle(
          fontFamily: 'Manrope',
          fontSize: 16,
          fontWeight: FontWeight.w700,
          color: charcoalInk,
        ),
        bodyLarge: TextStyle(
          fontFamily: 'Manrope',
          fontSize: 16,
          color: charcoalInk,
          height: 1.55,
        ),
        bodyMedium: TextStyle(
          fontFamily: 'Manrope',
          fontSize: 14,
          color: inkSecondary,
          height: 1.5,
        ),
      ),
      inputDecorationTheme: InputDecorationTheme(
        filled: true,
        fillColor: warmIvory,
        border: OutlineInputBorder(
          borderRadius: BorderRadius.circular(12),
          borderSide: const BorderSide(color: borderStrong),
        ),
        enabledBorder: OutlineInputBorder(
          borderRadius: BorderRadius.circular(12),
          borderSide: const BorderSide(color: borderHairline),
        ),
        focusedBorder: OutlineInputBorder(
          borderRadius: BorderRadius.circular(12),
          borderSide: const BorderSide(color: deepForest, width: 1.8),
        ),
        contentPadding: const EdgeInsets.symmetric(horizontal: 14, vertical: 14),
      ),
      elevatedButtonTheme: ElevatedButtonThemeData(
        style: ElevatedButton.styleFrom(
          backgroundColor: deepForest,
          foregroundColor: cardPorcelain,
          minimumSize: const Size(48, 48),
          shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(24)),
        ),
      ),
      filledButtonTheme: FilledButtonThemeData(
        style: FilledButton.styleFrom(
          backgroundColor: deepForest,
          foregroundColor: cardPorcelain,
          minimumSize: const Size(48, 48),
          shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(24)),
        ),
      ),
      outlinedButtonTheme: OutlinedButtonThemeData(
        style: OutlinedButton.styleFrom(
          foregroundColor: deepForest,
          side: const BorderSide(color: borderStrong),
          minimumSize: const Size(48, 48),
          shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(24)),
        ),
      ),
      dividerTheme: const DividerThemeData(
        color: Color(0x57B99A60),
        thickness: 1,
      ),
    );
  }
}
