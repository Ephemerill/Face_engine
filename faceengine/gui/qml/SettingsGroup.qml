import QtQuick
import "."

Column {
    id: g
    property string title
    default property alias rows: box.data
    width: parent ? parent.width : 600
    spacing: 8

    Text {
        leftPadding: 4
        text: g.title
        font.family: Theme.font; font.pixelSize: 13; font.weight: Font.DemiBold
        color: Theme.text
    }
    Rectangle {
        width: parent.width
        height: box.implicitHeight
        radius: 11
        color: Theme.group
        border.width: Theme.dark ? 0 : 0.5
        border.color: Theme.separator
        Column { id: box; width: parent.width }
    }
}
