import QtQuick
import QtQuick.Controls.Basic
import "."

TextField {
    id: f
    font.family: Theme.font
    font.pixelSize: 13
    color: Theme.text
    placeholderTextColor: Theme.tertiary
    selectionColor: Theme.accent
    selectedTextColor: "white"
    leftPadding: 10
    rightPadding: 10
    implicitHeight: 30
    verticalAlignment: TextInput.AlignVCenter
    background: Item {
        Rectangle {   // focus ring
            anchors.fill: parent
            anchors.margins: -3
            radius: 10
            color: "transparent"
            border.width: 3
            border.color: Qt.rgba(Theme.accent.r, Theme.accent.g, Theme.accent.b, 0.45)
            opacity: f.activeFocus ? 1 : 0
            Behavior on opacity { NumberAnimation { duration: Theme.fast } }
        }
        Rectangle {
            anchors.fill: parent
            radius: 7
            color: Theme.field
            border.width: 0.5
            border.color: f.activeFocus ? Theme.accent : Theme.fieldBorder
        }
    }
}
