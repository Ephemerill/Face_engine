pragma Singleton
import QtQuick

// macOS (Sonoma) inspired design tokens; follows the system light/dark setting live.
QtObject {
    readonly property bool dark: Qt.styleHints.colorScheme === Qt.ColorScheme.Dark

    readonly property color window:      dark ? "#1F1F21" : "#FFFFFF"
    readonly property color sidebar:     dark ? "#2A2A2D" : "#F2F2F4"
    readonly property color card:        dark ? "#2B2B2F" : "#FFFFFF"
    readonly property color cardHover:   dark ? "#333338" : "#F8F8FA"
    readonly property color group:       dark ? "#28282B" : "#F5F5F7"
    readonly property color separator:   dark ? "#3A3A3E" : "#E4E4E8"
    readonly property color hairline:    dark ? "#5AFFFFFF" : "#22000000"
    readonly property color text:        dark ? "#F2F2F7" : "#1D1D1F"
    readonly property color secondary:   dark ? "#A1A1A8" : "#6E6E73"
    readonly property color tertiary:    dark ? "#6C6C72" : "#AEAEB2"
    readonly property color accent:      dark ? "#0A84FF" : "#007AFF"
    readonly property color accentSoft:  Qt.rgba(accent.r, accent.g, accent.b, dark ? 0.26 : 0.12)
    readonly property color selection:   dark ? "#3B3B41" : "#E1E1E6"
    readonly property color hover:       dark ? "#14FFFFFF" : "#0B000000"
    readonly property color pressed:     dark ? "#24FFFFFF" : "#16000000"
    readonly property color buttonBg:    dark ? "#3A3A3F" : "#FFFFFF"
    readonly property color buttonBorder: dark ? "#00000000" : "#26000000"
    readonly property color field:       dark ? "#1B1B1D" : "#FFFFFF"
    readonly property color fieldBorder: dark ? "#4A4A50" : "#D0D0D6"
    readonly property color switchOff:   dark ? "#48484D" : "#E3E3E8"
    readonly property color segBg:       dark ? "#2F2F33" : "#EBEBEF"
    readonly property color segThumb:    dark ? "#5A5A60" : "#FFFFFF"
    readonly property color red:         dark ? "#FF453A" : "#FF3B30"
    readonly property color green:       dark ? "#30D158" : "#34C759"
    readonly property color orange:      dark ? "#FF9F0A" : "#FF9500"
    readonly property color purple:      dark ? "#BF5AF2" : "#AF52DE"
    readonly property color gray:        dark ? "#8E8E93" : "#8E8E93"
    readonly property color shadow:      dark ? "#99000000" : "#40000000"
    readonly property color scrim:       dark ? "#80000000" : "#33000000"

    readonly property string font: "Inter"
    readonly property int radius: 12
    readonly property int fast: 120
    readonly property int normal: 220
    readonly property int slow: 380
}
